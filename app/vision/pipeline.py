from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import logging
import threading
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.vision.navigation import LABELS_VI, horizontal_region
from app.vision.tracking import GreedyTracker
from app.vision.obstacles import ObstaclePolicy
from app.vision.depth_estimation import RelativeDepthEstimator
from app.vision.walking import WalkingGuidance

logger = logging.getLogger(__name__)
MODEL_ROOT = Path(__file__).resolve().parents[2] / "models" / "echocare_vision"


class VisionPipeline:
    """Single configured YOLO detector followed by tracking and normalization."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()
        self._tracker = GreedyTracker()
        self._obstacle_policy = ObstaclePolicy()
        self._depth = RelativeDepthEstimator(settings.depth_model_path, settings.depth_input_size) if settings.depth_enabled else None
        self._depth_frame_count = 0
        self._walking = WalkingGuidance()
        self._load_error: str | None = None
        if settings.model_path.is_file():
            self._load_model()
        else:
            self._load_error = f"Checkpoint not found: {settings.model_path}"

    @property
    def status(self) -> str:
        return "ready" if self._model is not None else "not_loaded"

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.settings.model_path))
            self._load_error = None
            logger.info("Loaded configured YOLO checkpoint %s", self.settings.model_path)
        except Exception as exc:
            self._model = None
            self._load_error = str(exc)
            logger.exception("Could not load configured YOLO checkpoint")

    def warmup(self) -> None:
        """Initialize inference kernels before the first user camera frame."""
        if self._model is None:
            return
        sample = np.zeros((self.settings.inference_size, self.settings.inference_size, 3), dtype=np.uint8)
        with self._lock:
            self._tracker.reset()
            self._obstacle_policy = ObstaclePolicy()
            self._model.predict(sample, conf=self.settings.confidence, imgsz=self.settings.inference_size,
                                verbose=False, device=self.settings.device, rect=False)
        logger.info("YOLO warmup complete at imgsz=%s", self.settings.inference_size)

    def reset_tracking(self) -> None:
        with self._lock:
            self._tracker.reset()
            self._obstacle_policy = ObstaclePolicy()
            self._walking = WalkingGuidance()

    def process_bytes(self, content: bytes) -> dict[str, Any]:
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image payload")
        return self.process_frame(image)

    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError(self._load_error or "YOLO checkpoint unavailable")

        height, width = frame.shape[:2]
        started = perf_counter()
        with self._lock:
            outputs = self._model.predict(
                frame,
                conf=self.settings.confidence,
                imgsz=self.settings.inference_size,
                verbose=False,
                device=self.settings.device,
                rect=False,
            )
            detections = self._normalize_outputs(outputs, width)
            detections = self._tracker.update(detections)
            frame_size = {"width": width, "height": height}
            obstacles = self._obstacle_policy.evaluate(detections, frame_size)
            depth_status = "disabled"
            walking = "disabled"
            depth_map = None
            if self._depth is not None:
                stable = self._walking.observe(frame)
                self._depth_frame_count += 1
                depth_status = self._depth.status
                if self._depth_frame_count == 1 and self._depth.load(self.settings.device):
                    depth_status = self._depth.status
                depth_status = self._depth.status
                walking = "unavailable" if stable else "scanning"
                if stable and depth_status == "ready":
                    try:
                        if self._depth_frame_count % self.settings.depth_interval_frames == 0:
                            depth_map = self._depth.estimate(frame)
                            if depth_map is not None:
                                self._depth.attach(depth_map, detections, (width, height))
                        walking = self._walking.confirm(depth_map, obstacles["state"])
                    except Exception:
                        logger.exception("Depth inference failed; keeping obstacle alerts active")
                        self._depth = None
                        depth_status = walking = "unavailable"
        elapsed_ms = (perf_counter() - started) * 1000
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "frame_size": {"width": width, "height": height},
            "model_version": self._model_version(),
            "inference_ms": round(elapsed_ms, 2),
            "detections": detections,
            "obstacles": obstacles,
            "walking": {"state": walking, "fresh": depth_map is not None and depth_status == "ready"},
            "depth": {"enabled": self._depth is not None, "status": depth_status,
                      "unit": "relative_depth" if depth_status == "ready" else None},
        }

    def _normalize_outputs(self, outputs: Any, frame_width: int) -> list[dict[str, Any]]:
        detections: list[dict[str, Any]] = []
        for output in outputs:
            for box in output.boxes:
                class_id = int(box.cls[0].item())
                label = str(output.names[class_id])
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
                detections.append({
                    "class_id": class_id,
                    "label": label,
                    "label_vi": LABELS_VI.get(label.casefold(), label),
                    "confidence": round(float(box.conf[0].item()), 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "region": horizontal_region((x1 + x2) / 2, frame_width),
                    "distance": {"value": None, "unit": None, "quality": "not_calibrated"},
                })
        return detections

    def _model_version(self) -> str:
        try:
            return self.settings.model_path.resolve().relative_to(MODEL_ROOT.resolve()).as_posix()
        except ValueError:
            return self.settings.model_path.name




