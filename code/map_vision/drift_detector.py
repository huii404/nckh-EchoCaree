"""
Phát hiện sai lệch bản đồ (Map Drift Detection) khi đồ vật trong nhà bị xê dịch
so với sơ đồ thiết lập ban đầu.
Khung sườn tích hợp: google-ai-edge/mediapipe (Apache-2.0) Object Detector.
"""

import json
import logging
import math
import os
import threading
import unicodedata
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

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "efficientdet_lite0.tflite"
DEFAULT_YOLO_OIV7_PATH = BASE_DIR / "models" / "yolov8s-oiv7.pt"
DEFAULT_YOLO_WORLD_PATH = BASE_DIR / "models" / "yolov8s-worldv2.pt"
DEFAULT_YOLO_WORLD_CLASSES = [
    "door",
    "stairs",
    "chair",
    "table",
    "sofa",
    "bed",
    "fan",
    "ceiling fan",
    "wardrobe",
    "cabinet",
    "slippers",
    "person",
    "clock",
    "tv",
    "potted plant",
    "bottle",
    "cup",
    "backpack",
]

_LABEL_ALIASES: Dict[str, str] = {
    "chair": "chair",
    "stool": "chair",
    "bench": "chair",
    "ghế": "chair",
    "ghe": "chair",
    "ghế tựa": "chair",
    "ghe tua": "chair",
    "ghế đẩu": "chair",
    "ghe dau": "chair",
    "ghế băng": "chair",
    "ghe bang": "chair",
    "dining table": "dining_table",
    "dining_table": "dining_table",
    "table": "dining_table",
    "coffee table": "dining_table",
    "coffee_table": "dining_table",
    "desk": "desk",
    "computer desk": "desk",
    "work desk": "desk",
    "kitchen & dining room table": "dining_table",
    "bàn": "dining_table",
    "ban": "dining_table",
    "bàn ăn": "dining_table",
    "ban an": "dining_table",
    "bàn trà": "dining_table",
    "ban tra": "dining_table",
    "bàn học": "dining_table",
    "ban hoc": "dining_table",
    "sofa": "sofa",
    "couch": "sofa",
    "studio couch": "sofa",
    "sofa bed": "sofa",
    "sofa_bed": "sofa",
    "loveseat": "sofa",
    "ghế sofa": "sofa",
    "ghe sofa": "sofa",
    "bed": "bed",
    "infant bed": "bed",
    "giường": "bed",
    "giuong": "bed",
    "fan": "fan",
    "mechanical fan": "fan",
    "mechanical_fan": "fan",
    "quạt": "fan",
    "quat": "fan",
    "quạt cây": "fan",
    "quat cay": "fan",
    "quạt bàn": "fan",
    "quat ban": "fan",
    "ceiling fan": "ceiling_fan",
    "ceiling_fan": "ceiling_fan",
    "quạt trần": "ceiling_fan",
    "quat tran": "ceiling_fan",
    "door": "door",
    "cửa": "door",
    "cua": "door",
    "cửa ra vào": "door",
    "cua ra vao": "door",
    "cửa chính": "door",
    "cua chinh": "door",
    "stairs": "stairs",
    "staircase": "stairs",
    "stairway": "stairs",
    "stair": "stairs",
    "cầu thang": "stairs",
    "cau thang": "stairs",
    "bậc thang": "stairs",
    "bac thang": "stairs",
    "wardrobe": "wardrobe",
    "closet": "wardrobe",
    "tủ quần áo": "wardrobe",
    "tu quan ao": "wardrobe",
    "cabinetry": "cabinet",
    "cabinet": "cabinet",
    "cupboard": "cabinet",
    "bathroom cabinet": "cabinet",
    "filing cabinet": "cabinet",
    "chest of drawers": "cabinet",
    "chest_of_drawers": "cabinet",
    "nightstand": "cabinet",
    "bookcase": "cabinet",
    "shelf": "cabinet",
    "tủ": "cabinet",
    "tu": "cabinet",
    "tủ gỗ": "cabinet",
    "tu go": "cabinet",
    "kệ": "cabinet",
    "ke": "cabinet",
    "slippers": "slippers",
    "slipper": "slippers",
    "sandal": "slippers",
    "sandals": "slippers",
    "footwear": "slippers",
    "shoe": "slippers",
    "shoes": "slippers",
    "boot": "slippers",
    "dép": "slippers",
    "dep": "slippers",
    "giày dép": "slippers",
    "giay dep": "slippers",
    "tv": "tv",
    "tivi": "tv",
    "television": "tv",
    "potted plant": "potted_plant",
    "potted_plant": "potted_plant",
    "houseplant": "potted_plant",
    "flowerpot": "potted_plant",
    "plant": "potted_plant",
    "cây cảnh": "potted_plant",
    "cay canh": "potted_plant",
    "chậu cây": "potted_plant",
    "chau cay": "potted_plant",
    "clock": "clock",
    "wall clock": "clock",
    "wall_clock": "clock",
    "alarm clock": "clock",
    "digital clock": "clock",
    "đồng hồ": "clock",
    "dong ho": "clock",
    "person": "person",
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "người": "person",
    "nguoi": "person",
    "bottle": "bottle",
    "chai": "bottle",
    "cup": "cup",
    "coffee cup": "cup",
    "coffee_cup": "cup",
    "mug": "cup",
    "cốc": "cup",
    "coc": "cup",
    "ly": "cup",
    "backpack": "backpack",
    "luggage and bags": "backpack",
    "ba lô": "backpack",
    "ba lo": "backpack",
    "suitcase": "suitcase",
    "vali": "suitcase",
    "refrigerator": "refrigerator",
    "tủ lạnh": "refrigerator",
    "tu lanh": "refrigerator",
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
    nfc = unicodedata.normalize("NFC", str(label))
    cleaned = " ".join(nfc.strip().lower().split())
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


def _sanitize_score_threshold(value: Any, default: float = 0.35) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(0.0, min(1.0, val))


def _sanitize_max_results(value: Any, default: int = 10) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    val = int(num)
    return 0 if val <= 0 else val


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
    """Adapter YOLOv8-OIV7 / MediaPipe ObjectDetector + phát hiện sai lệch đồ vật theo tọa độ thực."""

    def __init__(
        self,
        reference_map_path: str,
        model_path: Optional[str] = None,
        score_threshold: float = 0.35,
        max_results: int = 10,
        color_space: Optional[str] = "BGR",
        horizontal_fov_deg: float = 60.0,
        backend: str = "auto",
    ):
        self.reference_map_path = Path(reference_map_path)
        self.map_valid: bool = False
        self.map_errors: List[str] = []
        self.model_path = model_path
        self.score_threshold = _sanitize_score_threshold(score_threshold, default=0.35)
        self.max_results = _sanitize_max_results(max_results, default=10)
        self.color_space = (
            str(color_space).strip()
            if color_space is not None and str(color_space).strip()
            else "BGR"
        )
        self.horizontal_fov_deg = (
            float(horizontal_fov_deg) if _is_valid_number(horizontal_fov_deg) else 60.0
        )
        self.requested_backend = (backend or "auto").strip().lower()
        self.active_backend: Optional[str] = None
        self.detector = None
        self._detector_lock = threading.Lock()
        self.static_labels: set[str] = set()
        self.reference_objects = self._load_reference_objects()
        self._init_detector()

    def _resolve_mediapipe_path(self) -> Path:
        env_path = os.getenv("MEDIAPIPE_MODEL_PATH", "").strip()
        if env_path:
            cand = Path(env_path)
            if cand.exists() and cand.is_file():
                return cand
            if not cand.is_absolute():
                repo_cand = BASE_DIR / cand
                if repo_cand.exists() and repo_cand.is_file():
                    return repo_cand
            return cand
        return DEFAULT_MODEL_PATH

    def _resolve_yolo_path(
        self,
        default_local: Path,
        hub_name: str,
        env_keys: Tuple[str, ...] = ("YOLO_OIV7_MODEL_PATH", "YOLO_MODEL_PATH"),
    ) -> Optional[str]:
        for env_key in env_keys:
            env_val = os.getenv(env_key, "").strip()
            if not env_val or env_val.lower().endswith(".tflite"):
                continue
            cand = Path(env_val)
            if cand.exists() and cand.is_file():
                return str(cand)
            if not cand.is_absolute():
                repo_cand = BASE_DIR / cand
                if repo_cand.exists() and repo_cand.is_file():
                    return str(repo_cand)
            if "/" in env_val or "\\" in env_val or env_val.startswith("."):
                return None
            return env_val

        if default_local.exists() and default_local.is_file():
            return str(default_local)
        cwd_cand = Path(hub_name)
        if cwd_cand.exists() and cwd_cand.is_file():
            return str(cwd_cand)
        return None

    def _init_mediapipe(self, resolved: Path) -> None:
        if mp is None or mp_vision is None:
            return
        if not resolved.exists() or not resolved.is_file():
            return
        try:
            model_bytes = resolved.read_bytes()
            base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
            options = mp_vision.ObjectDetectorOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                max_results=max(1, self.max_results),
                score_threshold=self.score_threshold,
            )
            self.detector = mp_vision.ObjectDetector.create_from_options(options)
            self.active_backend = "mediapipe"
        except Exception as exc:  # pragma: no cover - safe fallback
            logger.warning("Không thể khởi tạo MediaPipe ObjectDetector từ %s: %s", resolved, exc)
            self.detector = None
            self.active_backend = None

    def _init_yolo(self, target: Optional[str], flavor: str = "yolo_oiv7") -> None:
        if YOLO is None or not target:
            return
        try:
            model = YOLO(str(target))
            if flavor == "yolo_world" and hasattr(model, "set_classes"):
                model.set_classes(DEFAULT_YOLO_WORLD_CLASSES)
            self.detector = model
            self.active_backend = flavor
        except Exception as exc:
            logger.warning("Không thể khởi tạo %s từ %s: %s", flavor, target, exc)
            self.detector = None
            self.active_backend = None

    def _init_detector(self) -> None:
        self.detector = None
        self.active_backend = None

        if self.model_path is not None:
            mp_str = str(self.model_path).strip()
            mp_lower = mp_str.lower()
            if mp_lower.endswith(".tflite"):
                cand = Path(mp_str)
                if not cand.exists() and not cand.is_absolute():
                    repo_cand = BASE_DIR / cand
                    if repo_cand.exists() and repo_cand.is_file():
                        cand = repo_cand
                self._init_mediapipe(cand)
                return

            if Path(mp_str).suffix.lower() in {".pt", ".onnx", ".engine"}:
                flavor = (
                    "yolo_world"
                    if self.requested_backend == "yolo_world" or "world" in mp_lower
                    else "yolo_oiv7"
                )
                cand = Path(mp_str)
                if cand.exists() and cand.is_file():
                    self._init_yolo(str(cand), flavor=flavor)
                elif not cand.is_absolute() and (BASE_DIR / cand).is_file():
                    self._init_yolo(str(BASE_DIR / cand), flavor=flavor)
                elif "/" in mp_str or "\\" in mp_str or mp_str.startswith("."):
                    return
                else:
                    self._init_yolo(mp_str, flavor=flavor)
                return

            cand = Path(mp_str)
            if not cand.exists() and not cand.is_absolute():
                repo_cand = BASE_DIR / cand
                if repo_cand.exists() and repo_cand.is_file():
                    cand = repo_cand
            self._init_mediapipe(cand)
            return

        eff_backend = self.requested_backend
        if eff_backend == "auto":
            eff_backend = (os.getenv("DETECTOR_BACKEND", "auto") or "auto").strip().lower()

        if eff_backend == "mediapipe":
            self._init_mediapipe(self._resolve_mediapipe_path())
            return
        if eff_backend == "yolo_world":
            self._init_yolo(
                self._resolve_yolo_path(
                    DEFAULT_YOLO_WORLD_PATH,
                    "yolov8s-worldv2.pt",
                    env_keys=("YOLO_WORLD_MODEL_PATH", "YOLO_MODEL_PATH"),
                ),
                flavor="yolo_world",
            )
            return
        if eff_backend == "yolo_oiv7":
            self._init_yolo(
                self._resolve_yolo_path(
                    DEFAULT_YOLO_OIV7_PATH,
                    "yolov8s-oiv7.pt",
                    env_keys=("YOLO_OIV7_MODEL_PATH", "YOLO_MODEL_PATH"),
                ),
                flavor="yolo_oiv7",
            )
            return

        # Auto: ưu tiên YOLOv8-OIV7, tự động fallback sang MediaPipe nếu thiếu weights/ultralytics
        self._init_yolo(
            self._resolve_yolo_path(
                DEFAULT_YOLO_OIV7_PATH,
                "yolov8s-oiv7.pt",
                env_keys=("YOLO_OIV7_MODEL_PATH", "YOLO_MODEL_PATH"),
            ),
            flavor="yolo_oiv7",
        )
        if self.detector is None:
            self._init_mediapipe(self._resolve_mediapipe_path())

    def close(self) -> None:
        """Giải phóng tài nguyên detector (đặc biệt cho MediaPipe ObjectDetector)."""
        if self.detector is not None and self.active_backend == "mediapipe":
            close_fn = getattr(self.detector, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self.detector = None

    def _load_reference_objects(self) -> List[Dict[str, Any]]:
        if not self.reference_map_path.exists():
            self.map_valid = False
            self.map_errors = [f"Không tìm thấy file bản đồ: {self.reference_map_path}"]
            return []
        try:
            data = json.loads(self.reference_map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.map_valid = False
            self.map_errors = [f"Lỗi đọc JSON bản đồ: {exc}"]
            logger.warning("Không đọc được file bản đồ %s: %s", self.reference_map_path, exc)
            return []
        from .map_converter import validate_indoor_map
        self.map_valid, self.map_errors = validate_indoor_map(data)
        if not isinstance(data, dict):
            return []
        if not self.map_valid:
            logger.warning("Bản đồ %s có lỗi cấu trúc: %s", self.reference_map_path, "; ".join(self.map_errors))
        self.static_labels = {
            _canonical_label(obj.get("label", ""))
            for obj in (data.get("static_landmarks") or [])
            if isinstance(obj, dict) and obj.get("label")
        }
        return data.get("movable_objects") or []

    def _build_detection_item(
        self,
        raw_label: str,
        score: float,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        frame_w: int,
    ) -> Dict[str, Any]:
        cx_ratio = ((x1 + x2) / 2.0) / max(1, frame_w)
        if cx_ratio < 0.35:
            direction = "Trái"
        elif cx_ratio > 0.65:
            direction = "Phải"
        else:
            direction = "Giữa"

        angle_deg = round((cx_ratio - 0.5) * self.horizontal_fov_deg, 2)
        return {
            "label": _canonical_label(raw_label),
            "raw_label": raw_label,
            "score": round(score, 4),
            "bbox": (x1, y1, x2, y2),
            "direction": direction,
            "angle_deg": angle_deg,
        }

    def detect_objects(
        self,
        current_frame: Optional[Any],
        color_space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Nhận diện đồ vật trong khung hình hiện tại bằng YOLOv8-OIV7 hoặc MediaPipe."""
        if current_frame is None or self.detector is None or self.max_results <= 0:
            return []

        eff_color_space = (
            color_space
            if (color_space is not None and str(color_space).strip())
            else self.color_space
        ) or "BGR"
        assume_bgr = str(eff_color_space).strip().upper() == "BGR"
        rgb_uint8 = _to_contiguous_rgb_uint8(current_frame, assume_bgr=assume_bgr)
        if rgb_uint8 is None:
            return []

        h, w = rgb_uint8.shape[:2]
        if h < 2 or w < 2:
            return []

        detections: List[Dict[str, Any]] = []
        if self.active_backend in ("yolo_oiv7", "yolo_world"):
            bgr_uint8 = np.ascontiguousarray(rgb_uint8[:, :, ::-1])
            with self._detector_lock:
                results = self.detector.predict(
                    source=bgr_uint8,
                    conf=self.score_threshold,
                    max_det=max(1, self.max_results),
                    agnostic_nms=True,
                    verbose=False,
                )
            res0 = results[0] if results else None
            boxes = getattr(res0, "boxes", None)
            names = getattr(res0, "names", None) or getattr(self.detector, "names", {}) or {}
            if boxes is not None and len(boxes) > 0:
                xyxy_raw = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
                conf_raw = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
                cls_raw = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)
                for coords, conf_val, cls_val in zip(xyxy_raw, conf_raw, cls_raw):
                    x1 = max(0, min(w, int(round(coords[0]))))
                    y1 = max(0, min(h, int(round(coords[1]))))
                    x2 = max(x1, min(w, int(round(coords[2]))))
                    y2 = max(y1, min(h, int(round(coords[3]))))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cls_id = int(cls_val)
                    if isinstance(names, dict):
                        raw_label = str(names.get(cls_id, cls_id))
                    elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                        raw_label = str(names[cls_id])
                    else:
                        raw_label = str(cls_id)
                    detections.append(
                        self._build_detection_item(
                            raw_label=raw_label,
                            score=float(conf_val),
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            frame_w=w,
                        )
                    )
            detections.sort(key=lambda item: item["score"], reverse=True)
            return detections[: self.max_results]

        if mp is None:
            return []

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_uint8)
        with self._detector_lock:
            detection_result = self.detector.detect(mp_image)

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
            detections.append(
                self._build_detection_item(
                    raw_label=raw_label,
                    score=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    frame_w=w,
                )
            )

        detections.sort(key=lambda item: item["score"], reverse=True)
        return detections[: self.max_results]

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

        heading_val = float(user_heading_deg) if _is_valid_number(user_heading_deg) else 0.0
        rad = math.radians(heading_val + angle_deg)
        return (
            user_xy[0] + d * math.sin(rad),
            user_xy[1] + d * math.cos(rad),
        )

    def check_drift(
        self,
        current_frame: Optional[Any] = None,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
        drift_threshold_m: Optional[float] = 0.5,
        user_position: Optional[Any] = None,
        user_heading_deg: Optional[float] = 0.0,
    ) -> Dict[str, Any]:
        """So sánh vị trí đồ vật hiện tại với bản đồ tham chiếu (`movable_objects`)."""
        if current_frame is None and not detected_objects:
            return {
                "has_drift": False,
                "drifted_items": [],
                "drift_details": [],
                "message": "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.",
            }

        safe_threshold_m = (
            float(drift_threshold_m)
            if _is_valid_number(drift_threshold_m) and float(drift_threshold_m) > 0.0
            else 0.5
        )
        safe_heading_deg = float(user_heading_deg) if _is_valid_number(user_heading_deg) else 0.0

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
                if offset_val >= safe_threshold_m:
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
                if "position_m" not in obs and "distance_m" not in obs:
                    continue

            if canon in self.static_labels and canon not in ref_by_label:
                continue

            matches = ref_by_label.get(canon, [])
            if not matches:
                continue

            world_xy = self._resolve_world_position(obs, user_xy, safe_heading_deg)
            if world_xy is None:
                continue

            best_ref = min(
                matches,
                key=lambda ref_pos: math.hypot(world_xy[0] - ref_pos[0], world_xy[1] - ref_pos[1]),
            )
            offset_val = math.hypot(world_xy[0] - best_ref[0], world_xy[1] - best_ref[1])
            if offset_val >= safe_threshold_m:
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
