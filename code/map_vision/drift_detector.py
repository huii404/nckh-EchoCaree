"""
Phát hiện sai lệch bản đồ (Map Drift Detection) khi đồ vật trong nhà bị xê dịch
so với sơ đồ thiết lập ban đầu.
Khung sườn tích hợp: google-ai-edge/mediapipe (Apache-2.0) Object Detector.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment]
    mp_vision = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "efficientdet_lite0.tflite"

_LABEL_ALIASES: Dict[str, str] = {
    "chair": "chair",
    "ghế": "chair",
    "ghe": "chair",
    "ghế tựa": "chair",
    "ghe tua": "chair",
    "dining table": "dining_table",
    "dining_table": "dining_table",
    "table": "dining_table",
    "bàn": "dining_table",
    "ban": "dining_table",
    "bàn ăn": "dining_table",
    "ban an": "dining_table",
    "sofa": "sofa",
    "couch": "sofa",
    "ghế sofa": "sofa",
    "ghe sofa": "sofa",
    "bed": "bed",
    "giường": "bed",
    "giuong": "bed",
    "fan": "fan",
    "quạt": "fan",
    "quat": "fan",
    "door": "door",
    "cửa": "door",
    "cua": "door",
    "tv": "tv",
    "tivi": "tv",
    "television": "tv",
    "potted plant": "potted_plant",
    "potted_plant": "potted_plant",
    "cây cảnh": "potted_plant",
    "cay canh": "potted_plant",
    "chậu cây": "potted_plant",
    "chau cay": "potted_plant",
    "person": "person",
    "người": "person",
    "nguoi": "person",
    "bottle": "bottle",
    "chai": "bottle",
    "cup": "cup",
    "cốc": "cup",
    "coc": "cup",
    "ly": "cup",
    "backpack": "backpack",
    "ba lô": "backpack",
    "ba lo": "backpack",
}

_DIRECTION_TO_ANGLE_DEG: Dict[str, float] = {
    "trái": -30.0,
    "trai": -30.0,
    "left": -30.0,
    "hơi lệch bên trái": -30.0,
    "giữa": 0.0,
    "giua": 0.0,
    "center": 0.0,
    "centre": 0.0,
    "ngay chính diện": 0.0,
    "phải": 30.0,
    "phai": 30.0,
    "right": 30.0,
    "hơi lệch bên phải": 30.0,
}


def _canonical_label(label: Any) -> str:
    """Chuẩn hóa nhãn tiếng Anh / COCO / tiếng Việt về dạng canonical snake_case."""
    if label is None:
        return ""
    cleaned = " ".join(str(label).strip().lower().split())
    if not cleaned:
        return ""
    if cleaned in _LABEL_ALIASES:
        return _LABEL_ALIASES[cleaned]
    underscored = cleaned.replace("-", "_").replace(" ", "_")
    return _LABEL_ALIASES.get(underscored, underscored)


def _to_contiguous_rgb_uint8(frame: Any, assume_bgr: bool = True) -> Optional[Any]:
    """
    Chuyển frame đầu vào (BGR/RGB/BGRA/RGBA/grayscale/float/non-contiguous/PIL)
    thành mảng NumPy `uint8` RGB C-contiguous có shape `(H, W, 3)`.
    Trả về `None` nếu `frame` rỗng hoặc không hợp lệ.
    """
    if frame is None or np is None:
        return None

    # Hỗ trợ PIL.Image (PIL luôn ở không gian RGB/RGBA/L)
    if not isinstance(frame, np.ndarray) and hasattr(frame, "convert"):
        try:
            pil_rgb = frame.convert("RGB")
            arr = np.asarray(pil_rgb, dtype=np.uint8)
            return np.ascontiguousarray(arr, dtype=np.uint8) if arr.size > 0 else None
        except Exception:
            return None

    try:
        arr = np.asarray(frame)
    except Exception:
        return None

    if arr.size == 0:
        return None

    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim not in (2, 3):
        return None

    if arr.dtype == np.bool_:
        arr_u8 = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.floating):
        arr_clean = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        min_v = float(np.min(arr_clean))
        max_v = float(np.max(arr_clean))
        if 0.0 <= min_v and max_v <= 1.0 + 1e-6:
            arr_clean = np.clip(arr_clean, 0.0, 1.0) * 255.0
        else:
            arr_clean = np.clip(arr_clean, 0.0, 255.0)
        arr_u8 = np.rint(arr_clean).astype(np.uint8)
    elif arr.dtype == np.uint8:
        arr_u8 = arr
    elif np.issubdtype(arr.dtype, np.integer):
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        return None

    if arr_u8.ndim == 2:
        rgb = np.repeat(arr_u8[:, :, np.newaxis], 3, axis=2)
    else:
        channels = arr_u8.shape[2]
        if channels == 1:
            rgb = np.repeat(arr_u8, 3, axis=2)
        elif channels == 2:
            rgb = np.repeat(arr_u8[:, :, :1], 3, axis=2)
        elif channels == 3:
            rgb = arr_u8[:, :, ::-1] if assume_bgr else arr_u8
        elif channels >= 4:
            rgb = arr_u8[:, :, 2::-1] if assume_bgr else arr_u8[:, :, :3]
        else:
            return None

    if rgb.shape[0] <= 0 or rgb.shape[1] <= 0 or rgb.shape[2] != 3:
        return None

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_xy(value: Any) -> Optional[Tuple[float, float]]:
    if isinstance(value, dict):
        x = value.get("x_m", value.get("x"))
        y = value.get("y_m", value.get("y"))
        if _is_valid_number(x) and _is_valid_number(y):
            return (float(x), float(y))
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if _is_valid_number(value[0]) and _is_valid_number(value[1]):
            return (float(value[0]), float(value[1]))
    return None


class MapDriftDetector:
    """Adapter MediaPipe ObjectDetector + phát hiện sai lệch đồ vật theo tọa độ thực."""

    def __init__(
        self,
        reference_map_path: str,
        model_path: Optional[str] = None,
        score_threshold: float = 0.35,
        max_results: int = 10,
        color_space: str = "BGR",
        horizontal_fov_deg: float = 60.0,
    ):
        self.reference_map_path = Path(reference_map_path)
        self.model_path = model_path
        self.score_threshold = float(score_threshold)
        self.max_results = int(max_results)
        self.color_space = color_space
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.detector = None
        self.static_labels: set[str] = set()
        self.reference_objects = self._load_reference_objects()
        self._init_detector()

    def _init_detector(self) -> None:
        if mp is None or mp_vision is None:
            return
        resolved = Path(self.model_path) if self.model_path is not None else DEFAULT_MODEL_PATH
        if not resolved.exists() or not resolved.is_file():
            return
        try:
            model_bytes = resolved.read_bytes()
            base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
            options = mp_vision.ObjectDetectorOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                max_results=self.max_results,
                score_threshold=self.score_threshold,
            )
            self.detector = mp_vision.ObjectDetector.create_from_options(options)
        except Exception as exc:  # pragma: no cover - safe fallback
            logger.warning("Không thể khởi tạo MediaPipe ObjectDetector từ %s: %s", resolved, exc)
            self.detector = None

    def _load_reference_objects(self) -> List[Dict[str, Any]]:
        if not self.reference_map_path.exists():
            return []
        try:
            data = json.loads(self.reference_map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Không đọc được file bản đồ %s: %s", self.reference_map_path, exc)
            return []
        self.static_labels = {
            _canonical_label(obj.get("label", ""))
            for obj in data.get("static_landmarks", [])
            if isinstance(obj, dict) and obj.get("label")
        }
        return data.get("movable_objects", [])

    def detect_objects(
        self,
        current_frame: Optional[Any],
        color_space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Nhận diện đồ vật trong khung hình hiện tại bằng MediaPipe ObjectDetector."""
        if current_frame is None or self.detector is None or mp is None:
            return []

        assume_bgr = (color_space or self.color_space).strip().upper() == "BGR"
        rgb_uint8 = _to_contiguous_rgb_uint8(current_frame, assume_bgr=assume_bgr)
        if rgb_uint8 is None:
            return []

        h, w = rgb_uint8.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_uint8)
        detection_result = self.detector.detect(mp_image)

        detections: List[Dict[str, Any]] = []
        for det in getattr(detection_result, "detections", []) or []:
            categories = getattr(det, "categories", None) or []
            if not categories:
                continue
            top_cat = categories[0]
            raw_label = str(
                getattr(top_cat, "category_name", None)
                or getattr(top_cat, "display_name", None)
                or "object"
            )
            score = float(getattr(top_cat, "score", 0.0) or 0.0)
            bb = det.bounding_box
            x1 = max(0, min(w, int(bb.origin_x)))
            y1 = max(0, min(h, int(bb.origin_y)))
            x2 = max(x1, min(w, int(bb.origin_x + bb.width)))
            y2 = max(y1, min(h, int(bb.origin_y + bb.height)))
            if x2 <= x1 or y2 <= y1:
                continue

            cx_ratio = ((x1 + x2) / 2.0) / max(1, w)
            if cx_ratio < 0.35:
                direction = "Trái"
            elif cx_ratio > 0.65:
                direction = "Phải"
            else:
                direction = "Giữa"

            angle_deg = round((cx_ratio - 0.5) * self.horizontal_fov_deg, 2)
            detections.append(
                {
                    "label": _canonical_label(raw_label),
                    "raw_label": raw_label,
                    "score": round(score, 4),
                    "bbox": (x1, y1, x2, y2),
                    "direction": direction,
                    "angle_deg": angle_deg,
                }
            )

        detections.sort(key=lambda item: item["score"], reverse=True)
        return detections

    def _build_reference_lookup(self) -> Dict[str, List[Tuple[float, float]]]:
        ref_by_label: Dict[str, List[Tuple[float, float]]] = {}
        for ref in self.reference_objects:
            if not isinstance(ref, dict):
                continue
            canon = _canonical_label(ref.get("label", ""))
            pos = _parse_xy(ref.get("position_m"))
            if canon and pos is not None:
                ref_by_label.setdefault(canon, []).append(pos)
        return ref_by_label

    def _resolve_world_position(
        self,
        obs: Dict[str, Any],
        user_xy: Optional[Tuple[float, float]],
        user_heading_deg: float,
    ) -> Optional[Tuple[float, float]]:
        for key in ("position_m", "world_position_m", "coords"):
            if key in obs:
                pos = _parse_xy(obs[key])
                if pos is not None:
                    return pos
        if "x_m" in obs and "y_m" in obs:
            pos = _parse_xy({"x_m": obs["x_m"], "y_m": obs["y_m"]})
            if pos is not None:
                return pos

        if user_xy is None:
            return None

        dist = obs.get("raw_distance_m", obs.get("distance_m"))
        if not _is_valid_number(dist) or float(dist) <= 0.0:
            return None
        d = float(dist)

        if _is_valid_number(obs.get("angle_deg")):
            angle_deg = float(obs["angle_deg"])
        else:
            dir_str = str(obs.get("direction", "")).strip().lower()
            angle_deg = _DIRECTION_TO_ANGLE_DEG.get(dir_str, 0.0)

        rad = math.radians(float(user_heading_deg) + angle_deg)
        return (
            user_xy[0] + d * math.sin(rad),
            user_xy[1] + d * math.cos(rad),
        )

    def check_drift(
        self,
        current_frame: Optional[Any] = None,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
        drift_threshold_m: float = 0.5,
        user_position: Optional[Any] = None,
        user_heading_deg: float = 0.0,
    ) -> Dict[str, Any]:
        """So sánh vị trí đồ vật hiện tại với bản đồ tham chiếu (`movable_objects`)."""
        if current_frame is None and not detected_objects:
            return {
                "has_drift": False,
                "drifted_items": [],
                "drift_details": [],
                "message": "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.",
            }

        objects = (
            detected_objects
            if detected_objects is not None
            else self.detect_objects(current_frame)
        )
        user_xy = _parse_xy(user_position)
        ref_by_label = self._build_reference_lookup()

        drifted_items: List[str] = []
        drift_details: List[Dict[str, Any]] = []

        for obs in objects:
            if not isinstance(obs, dict):
                continue
            raw_label = str(obs.get("label", "đồ vật"))
            canon = _canonical_label(raw_label)

            if "offset_m" in obs and _is_valid_number(obs["offset_m"]):
                offset_val = float(obs["offset_m"])
                if offset_val >= drift_threshold_m:
                    drifted_items.append(raw_label)
                    drift_details.append(
                        {
                            "label": raw_label,
                            "canonical_label": canon,
                            "offset_m": round(offset_val, 3),
                            "source": "explicit_offset",
                        }
                    )
                continue

            if canon in self.static_labels and canon not in ref_by_label:
                continue

            matches = ref_by_label.get(canon, [])
            if not matches:
                continue

            world_xy = self._resolve_world_position(obs, user_xy, user_heading_deg)
            if world_xy is None:
                continue

            best_ref = min(
                matches,
                key=lambda ref_pos: math.hypot(world_xy[0] - ref_pos[0], world_xy[1] - ref_pos[1]),
            )
            offset_val = math.hypot(world_xy[0] - best_ref[0], world_xy[1] - best_ref[1])
            if offset_val >= drift_threshold_m:
                drifted_items.append(raw_label)
                drift_details.append(
                    {
                        "label": raw_label,
                        "canonical_label": canon,
                        "expected_position_m": [best_ref[0], best_ref[1]],
                        "observed_position_m": [round(world_xy[0], 3), round(world_xy[1], 3)],
                        "offset_m": round(offset_val, 3),
                        "source": "world_coordinate",
                    }
                )

        if drifted_items:
            joined = ", ".join(drifted_items)
            return {
                "has_drift": True,
                "drifted_items": drifted_items,
                "drift_details": drift_details,
                "message": f"Phát hiện xê dịch vị trí: {joined}. Hãy di chuyển chậm lại.",
            }

        return {
            "has_drift": False,
            "drifted_items": [],
            "drift_details": [],
            "message": "Vị trí đồ vật khớp với bản đồ gốc.",
        }


def check_map_drift(reference_map_path: str, current_frame: Optional[Any] = None) -> Dict[str, Any]:
    """Hàm tiện ích tương thích ngược với pipeline cũ."""
    detector = MapDriftDetector(reference_map_path=reference_map_path)
    return detector.check_drift(current_frame=current_frame)
