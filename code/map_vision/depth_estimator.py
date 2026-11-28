"""
Ước lượng khoảng cách (đơn vị: mét) từ ảnh Camera đơn.
Khung sườn tích hợp: DepthAnything/Depth-Anything-V2 (Apache-2.0, bản Metric Indoor Small).
"""

import logging
import math
import threading
from pathlib import Path
from statistics import median
from typing import Any, Dict, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]

from .drift_detector import _canonical_label, _to_contiguous_rgb_uint8

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

DEFAULT_REFERENCE_WIDTHS_M: Dict[str, float] = {
    "door": 0.85,
    "chair": 0.50,
    "sofa": 1.40,
    "dining_table": 1.10,
    "table": 1.10,
    "coffee_table": 0.80,
    "bed": 1.60,
    "stairs": 1.00,
    "fan": 0.42,
    "ceiling_fan": 1.20,
    "wardrobe": 1.20,
    "cabinet": 0.90,
    "slippers": 0.24,
    "clock": 0.35,
    "potted_plant": 0.35,
    "person": 0.48,
    "tv": 0.90,
    "laptop": 0.35,
    "backpack": 0.35,
    "suitcase": 0.45,
    "refrigerator": 0.70,
    "bottle": 0.08,
    "cup": 0.09,
    "human_face": 0.145,
    "face": 0.145,
    "human_head": 0.16,
    "human_body": 0.48,
    "desk": 1.20,
    "couch": 1.40,
    "cell_phone": 0.075,
    "mobile_phone": 0.075,
}

DEFAULT_REFERENCE_HEIGHTS_M: Dict[str, float] = {
    "door": 2.00,
    "person": 1.65,
    "chair": 0.85,
    "dining_table": 0.75,
    "table": 0.75,
    "coffee_table": 0.45,
    "sofa": 0.80,
    "bed": 0.55,
    "stairs": 1.80,
    "fan": 1.10,
    "ceiling_fan": 0.40,
    "wardrobe": 2.00,
    "cabinet": 1.20,
    "slippers": 0.08,
    "clock": 0.35,
    "potted_plant": 0.60,
    "tv": 0.55,
    "suitcase": 0.65,
    "refrigerator": 1.70,
    "bottle": 0.25,
    "cup": 0.12,
    "human_face": 0.19,
    "face": 0.19,
    "human_head": 0.22,
    "human_body": 1.65,
    "desk": 0.75,
    "couch": 0.80,
    "cell_phone": 0.15,
    "mobile_phone": 0.15,
}


class MetricDepthEstimator:
    """
    Adapter cho Depth-Anything-V2-Small (Metric Depth Indoor).
    Quy trình: Frame -> Depth Map (mét) -> Cắt vùng lõi 30–40% bbox -> Trung vị (Median)
               -> Hiệu chuẩn Pinhole (nếu có vật mốc chuẩn).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        input_size: Optional[Tuple[int, int]] = (280, 364),
        focal_length_px: float = 750.0,
        local_files_only: bool = True,
        preload: bool = False,
    ):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.input_size = input_size
        self.focal_length_px = float(focal_length_px)
        self.local_files_only = local_files_only

        self.model = None
        self.processor = None
        self.pinhole_scale: float = 1.0
        self._torch = None
        self._load_attempted: bool = False
        self._load_error: Optional[str] = None
        self._model_lock = threading.Lock()
        self.last_depth_is_fallback = False

        if preload:
            self.ensure_loaded(strict=False)

    def ensure_loaded(self, strict: bool = False) -> bool:
        """Nạp model Depth-Anything-V2 Metric Indoor từ cache offline hoặc đường dẫn chỉ định."""
        if self.model is not None and self.processor is not None:
            return True
        with self._model_lock:
            if self.model is not None and self.processor is not None:
                return True
            if self._load_attempted and not strict:
                return False

            self._load_attempted = True
            model_ref = self.checkpoint_path if self.checkpoint_path else DEFAULT_MODEL_ID

            # Nếu là đường dẫn local rõ ràng nhưng không tồn tại (chỉ kiểm tra khi có đuôi file hoặc path gốc)
            if self.checkpoint_path is not None:
                cand_path = Path(self.checkpoint_path)
                if cand_path.suffix in {".pth", ".pt", ".onnx", ".safetensors"} and not cand_path.exists():
                    self._load_error = f"Không tìm thấy checkpoint: {self.checkpoint_path}"
                    if strict:
                        raise FileNotFoundError(self._load_error)
                    return False

            try:
                import torch
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation

                self._torch = torch
                processor = AutoImageProcessor.from_pretrained(
                    model_ref,
                    local_files_only=self.local_files_only,
                )
                model = AutoModelForDepthEstimation.from_pretrained(
                    model_ref,
                    local_files_only=self.local_files_only,
                )
                model.to(self.device)
                model.eval()
                self.processor = processor
                self.model = model
                self._load_error = None
                return True
            except Exception as exc:
                self.model = None
                self.processor = None
                self._load_error = str(exc)
                logger.warning("Không thể nạp Depth-Anything-V2 (%s): %s", model_ref, exc)
                if strict:
                    raise
                return False

    def _resize_tiny_rgb(self, rgb: Any, min_side: int = 14) -> Any:
        h, w = rgb.shape[:2]
        if h >= min_side and w >= min_side:
            return rgb
        target_w = max(min_side, w)
        target_h = max(min_side, h)
        if cv2 is not None:
            return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        if PILImage is not None:
            return np.asarray(
                PILImage.fromarray(rgb).resize((target_w, target_h)),
                dtype=np.uint8,
            )
        rep_h = max(1, math.ceil(target_h / h))
        rep_w = max(1, math.ceil(target_w / w))
        return np.repeat(np.repeat(rgb, rep_h, axis=0), rep_w, axis=1)[:target_h, :target_w]

    def predict_depth_map(self, frame_bgr: Any, assume_bgr: bool = True) -> Optional[Any]:
        """Trả depth map (H, W) theo mét, hoặc `None` nếu frame/model không dùng được."""
        if np is None:
            self.last_depth_is_fallback = True
            return None

        if frame_bgr is None:
            self.last_depth_is_fallback = True
            return None

        rgb = _to_contiguous_rgb_uint8(frame_bgr, assume_bgr=assume_bgr)
        if rgb is None:
            self.last_depth_is_fallback = True
            return None

        orig_h, orig_w = rgb.shape[:2]
        if not self.ensure_loaded(strict=False):
            self.last_depth_is_fallback = True
            return None

        self.last_depth_is_fallback = False

        rgb_in = self._resize_tiny_rgb(rgb, min_side=14)
        proc_kwargs: Dict[str, Any] = {
            "images": rgb_in,
            "return_tensors": "pt",
            "input_data_format": "channels_last",
        }
        if self.input_size is not None:
            proc_kwargs["size"] = {
                "height": int(self.input_size[0]),
                "width": int(self.input_size[1]),
            }

        inputs = self.processor(**proc_kwargs)
        inputs = {
            k: (v.to(self.device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        with self._torch.inference_mode():
            outputs = self.model(**inputs)
            post_processed = self.processor.post_process_depth_estimation(
                outputs,
                target_sizes=[(orig_h, orig_w)],
            )
            depth_tensor = post_processed[0]["predicted_depth"]
            depth_map = depth_tensor.detach().cpu().numpy().astype(np.float32)
            if depth_map.shape != (orig_h, orig_w):
                if depth_map.size == orig_h * orig_w:
                    depth_map = depth_map.reshape((orig_h, orig_w))
                else:
                    if cv2 is not None:
                        depth_map = cv2.resize(depth_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                    elif PILImage is not None:
                        depth_map = np.asarray(
                            PILImage.fromarray(depth_map).resize((orig_w, orig_h), resample=PILImage.Resampling.BILINEAR),
                            dtype=np.float32,
                        )
                    else:
                        raise RuntimeError("Depth map shape mismatch and no spatial resize backend is available")

        depth_map = np.nan_to_num(depth_map, nan=0.0, posinf=20.0, neginf=0.0)
        return np.clip(depth_map, 0.0, None).astype(np.float32)

    def _compute_pinhole_distance(
        self,
        bbox: Tuple[int, int, int, int],
        real_width_m: Optional[float] = None,
        real_height_m: Optional[float] = None,
        label: Optional[str] = None,
        focal_length_px: Optional[float] = None,
        image_width: Optional[int] = None,
    ) -> Optional[float]:
        x1, y1, x2, y2 = bbox
        bw = max(0, int(x2) - int(x1))
        bh = max(0, int(y2) - int(y1))
        if focal_length_px is not None:
            f_px = float(focal_length_px)
        elif image_width is not None and image_width > 0 and self.focal_length_px == 750.0:
            # Tự ước lượng tiêu cự theo bề rộng ảnh (~60 deg HFOV => f_px ~ 0.88 * w)
            f_px = 0.88 * float(image_width)
        else:
            f_px = self.focal_length_px
        if f_px <= 0.0:
            return None

        canon = _canonical_label(label) if label else ""
        if real_width_m is None and real_height_m is None and canon:
            real_width_m = DEFAULT_REFERENCE_WIDTHS_M.get(canon)
            if real_width_m is None:
                real_height_m = DEFAULT_REFERENCE_HEIGHTS_M.get(canon)

        estimates = []
        if real_width_m is not None and real_width_m > 0.0 and bw > 0:
            estimates.append((float(real_width_m) * f_px) / float(bw))
        if real_height_m is not None and real_height_m > 0.0 and bh > 0:
            estimates.append((float(real_height_m) * f_px) / float(bh))

        if not estimates:
            return None
        return float(sum(estimates) / len(estimates))

    def estimate_reference_distance_m(
        self,
        bbox: Tuple[int, int, int, int],
        label: str,
        image_width: int,
    ) -> Optional[float]:
        """Estimate distance from a detected object's reference size when metric depth is unavailable."""
        estimate = self._compute_pinhole_distance(
            bbox=bbox,
            label=label,
            image_width=image_width,
        )
        if estimate is None or not math.isfinite(estimate) or estimate <= 0.0:
            return None
        return max(0.05, min(20.0, estimate * self.pinhole_scale))

    def estimate_object_distance_raw_m(
        self,
        depth_map: Any,
        bbox: Tuple[int, int, int, int],
        core_ratio: float = 0.35,
        pinhole_scale: Optional[float] = None,
        label: Optional[str] = None,
        real_width_m: Optional[float] = None,
        real_height_m: Optional[float] = None,
        focal_length_px: Optional[float] = None,
        use_pinhole_hybrid: bool = False,
    ) -> float:
        """
        Tính khoảng cách thô (float chưa làm tròn) tới vật thể trong bbox `(x1, y1, x2, y2)`.
        Cắt vùng lõi (mặc định 35% ở tâm bbox) để tránh nhiễu nền phía sau.
        """
        if depth_map is None:
            return 0.0

        scale = self.pinhole_scale if pinhole_scale is None else float(pinhole_scale)

        if np is None or not hasattr(depth_map, "shape"):
            if isinstance(depth_map, (list, tuple)) and depth_map and isinstance(depth_map[0], (list, tuple)):
                flat = [v for row in depth_map for v in row]
                return float(median(flat)) * scale if flat else 0.0
            return 0.0

        if not isinstance(depth_map, np.ndarray) or depth_map.ndim < 2 or depth_map.size == 0:
            return 0.0

        h, w = depth_map.shape[:2]
        if h <= 0 or w <= 0:
            return 0.0

        x1_raw, y1_raw, x2_raw, y2_raw = bbox
        x1 = max(0, min(w, int(x1_raw)))
        y1 = max(0, min(h, int(y1_raw)))
        x2 = max(0, min(w, int(x2_raw)))
        y2 = max(0, min(h, int(y2_raw)))
        if x2 <= x1 or y2 <= y1:
            return 0.0

        clamped_ratio = max(0.05, min(1.0, float(core_ratio)))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_w = max(1, int((x2 - x1) * clamped_ratio / 2.0))
        half_h = max(1, int((y2 - y1) * clamped_ratio / 2.0))

        rx1, rx2 = max(0, int(cx - half_w)), min(w, int(cx + half_w))
        ry1, ry2 = max(0, int(cy - half_h)), min(h, int(cy + half_h))
        if rx2 <= rx1:
            rx1 = max(0, min(w - 1, int(cx)))
            rx2 = min(w, rx1 + 1)
        if ry2 <= ry1:
            ry1 = max(0, min(h - 1, int(cy)))
            ry2 = min(h, ry1 + 1)

        core_patch = depth_map[ry1:ry2, rx1:rx2]
        if core_patch.size == 0:
            return 0.0

        valid = core_patch[np.isfinite(core_patch) & (core_patch > 0.0)]
        if valid.size == 0:
            valid = core_patch[np.isfinite(core_patch) & (core_patch >= 0.0)]
        if valid.size == 0:
            return 0.0

        metric_dist = float(np.median(valid)) * scale
        if use_pinhole_hybrid:
            d_pinhole = self._compute_pinhole_distance(
                bbox=(x1, y1, x2, y2),
                real_width_m=real_width_m,
                real_height_m=real_height_m,
                label=label,
                focal_length_px=focal_length_px,
                image_width=w,
            )
            if d_pinhole is not None and math.isfinite(d_pinhole) and d_pinhole > 0.0:
                if metric_dist <= 0.0:
                    return float(max(0.05, min(20.0, d_pinhole)))
                canon = _canonical_label(label) if label else ""
                if canon in {"human_face", "face", "human_head", "bottle", "cup", "cell_phone", "mobile_phone"}:
                    blended = 0.20 * metric_dist + 0.80 * d_pinhole
                else:
                    blended = 0.30 * metric_dist + 0.70 * d_pinhole
                return float(max(0.05, min(20.0, blended)))

        return float(max(0.0, metric_dist))

    def estimate_object_distance_m(
        self,
        depth_map: Any,
        bbox: Tuple[int, int, int, int],
        core_ratio: float = 0.35,
        pinhole_scale: Optional[float] = None,
        round_to_half_m: bool = True,
        **kwargs: Any,
    ) -> float:
        """
        Tính khoảng cách (mét) tới vật thể trong bbox `(x1, y1, x2, y2)`.
        Mặc định làm tròn bước 0.5m để đọc TTS tự nhiên (`round_to_half_m=True`).
        """
        raw_distance = self.estimate_object_distance_raw_m(
            depth_map=depth_map,
            bbox=bbox,
            core_ratio=core_ratio,
            pinhole_scale=pinhole_scale,
            **kwargs,
        )
        if round_to_half_m:
            return round(raw_distance * 2.0) / 2.0
        return raw_distance

    def calibrate_pinhole_scale(
        self,
        measured_distance_m: float,
        reference_real_height_m: Optional[float] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        focal_length_px: Optional[float] = None,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
        reference_real_width_m: Optional[float] = None,
        label: Optional[str] = None,
        ema_alpha: float = 1.0,
        update_state: bool = True,
        image_width: Optional[int] = None,
    ) -> float:
        """
        Tự hiệu chuẩn hệ số tỷ lệ Pinhole từ vật mốc có kích thước thực đã biết (vd: cửa 0.85m).
        """
        if bbox is None or measured_distance_m <= 0.0 or not math.isfinite(measured_distance_m):
            return self.pinhole_scale

        d_pinhole = self._compute_pinhole_distance(
            bbox=bbox,
            real_width_m=reference_real_width_m,
            real_height_m=reference_real_height_m,
            label=label,
            focal_length_px=focal_length_px,
            image_width=image_width,
        )
        if d_pinhole is None or not math.isfinite(d_pinhole) or d_pinhole <= 0.0:
            return self.pinhole_scale

        raw_scale = max(min_scale, min(max_scale, d_pinhole / float(measured_distance_m)))
        alpha = max(0.0, min(1.0, float(ema_alpha)))
        new_scale = (1.0 - alpha) * self.pinhole_scale + alpha * raw_scale
        new_scale = max(min_scale, min(max_scale, float(new_scale)))
        if update_state:
            self.pinhole_scale = new_scale
        return new_scale

    def estimate_min_distance_m(
        self,
        depth_map: Any,
        roi_margin: float = 0.2,
        percentile: float = 5.0,
        pinhole_scale: Optional[float] = None,
    ) -> float:
        """
        Ước lượng khoảng cách vật cản gần nhất trong vùng hành lang trung tâm của toàn khung hình
        (dùng phân vị thứ 5 để lọc nhiễu ngoại lai đơn điểm).
        """
        if depth_map is None:
            return 0.0

        scale = self.pinhole_scale if pinhole_scale is None else float(pinhole_scale)
        if np is None or not hasattr(depth_map, "shape"):
            if isinstance(depth_map, (list, tuple)) and depth_map and isinstance(depth_map[0], (list, tuple)):
                flat = [v for row in depth_map for v in row if v and v > 0]
                return float(min(flat)) * scale if flat else 0.0
            return 0.0

        if not isinstance(depth_map, np.ndarray) or depth_map.ndim < 2 or depth_map.size == 0:
            return 0.0

        h, w = depth_map.shape[:2]
        if h <= 0 or w <= 0:
            return 0.0

        margin = max(0.0, min(0.45, float(roi_margin)))
        y1 = int(h * margin)
        y2 = max(y1 + 1, int(h * (1.0 - margin)))
        x1 = int(w * margin)
        x2 = max(x1 + 1, int(w * (1.0 - margin)))

        roi = depth_map[y1:y2, x1:x2]
        valid = roi[np.isfinite(roi) & (roi >= 0.05)]
        if valid.size == 0:
            valid = depth_map[np.isfinite(depth_map) & (depth_map > 0.0)]
        if valid.size == 0:
            return 0.0

        try:
            percentile_value = float(percentile)
        except (TypeError, ValueError):
            percentile_value = 5.0
        if not math.isfinite(percentile_value):
            percentile_value = 5.0
        percentile_value = max(0.0, min(100.0, percentile_value))
        return float(np.percentile(valid, percentile_value)) * scale
