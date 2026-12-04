"""Optional relative monocular depth estimation using Depth Anything V2 Small."""
from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class RelativeDepthEstimator:
    """Produce per-box near/medium/far hints from a monocular RGB frame.

    Depth Anything V2 Small produces relative depth by default. Values here are
    intentionally presented as qualitative proximity, never as meters.
    """

    CONFIG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}

    def __init__(self, checkpoint: Path, input_size: int = 518) -> None:
        self.checkpoint = Path(checkpoint)
        self.input_size = input_size
        self._model = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._error: str | None = None

    @property
    def status(self) -> str:
        if self._model is not None:
            return "ready"
        return "unavailable" if self._error else "not_loaded"

    @property
    def error(self) -> str | None:
        return self._error

    def load(self, device: str = "cpu") -> bool:
        if self._model is not None:
            return True
        if not self.checkpoint.is_file():
            self._error = f"Depth checkpoint not found: {self.checkpoint}"
            return False
        try:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2

            model = DepthAnythingV2(**self.CONFIG)
            model.load_state_dict(torch.load(str(self.checkpoint), map_location="cpu"))
            chosen_device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
            model = model.to(chosen_device).eval()
            self._model, self._device, self._error = model, chosen_device, None
            logger.info("Loaded relative depth model %s on %s", self.checkpoint, chosen_device)
            return True
        except Exception as exc:
            self._error = str(exc)
            logger.warning("Relative depth model unavailable: %s", exc)
            return False

    def estimate(self, frame: np.ndarray) -> np.ndarray | None:
        if self._model is None:
            return None
        with self._lock:
            return self._model.infer_image(frame, self.input_size)

    @staticmethod
    def _box_depth(depth: np.ndarray, bbox: list[float], frame_size: tuple[int, int]) -> float | None:
        height, width = depth.shape[:2]
        frame_width, frame_height = frame_size
        if not frame_width or not frame_height:
            return None
        x1 = max(0, min(width - 1, int(bbox[0] / frame_width * width)))
        y1 = max(0, min(height - 1, int(bbox[1] / frame_height * height)))
        x2 = max(x1 + 1, min(width, int(bbox[2] / frame_width * width)))
        y2 = max(y1 + 1, min(height, int(bbox[3] / frame_height * height)))
        # Ignore box edges, where background often leaks into the sample.
        pad_x, pad_y = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
        crop = depth[y1 + pad_y:y2 - pad_y or y2, x1 + pad_x:x2 - pad_x or x2]
        valid = crop[np.isfinite(crop)]
        return float(np.median(valid)) if valid.size else None

    @classmethod
    def attach(cls, depth: np.ndarray, detections: list[dict[str, Any]], frame_size: tuple[int, int]) -> None:
        """Attach relative depth and robust frame-relative proximity buckets."""
        samples: list[tuple[dict[str, Any], float]] = []
        for item in detections:
            value = cls._box_depth(depth, item["bbox"], frame_size)
            if value is not None:
                samples.append((item, value))
        if not samples:
            return
        values = np.asarray([value for _, value in samples], dtype=np.float32)
        low, high = np.percentile(values, [25, 75]) if len(values) >= 4 else (float(values.min()), float(values.max()))
        span = float(high - low)
        for item, value in samples:
            if span < 1e-6:
                level = "unknown"
                normalized = 0.5
            else:
                normalized = float(np.clip((value - low) / span, 0, 1))
                level = "near" if normalized >= 0.67 else "far" if normalized <= 0.33 else "medium"
            item["distance"] = {"value": round(value, 4), "unit": "relative_depth",
                                "level": level, "quality": "monocular_relative"}
            proximity = item.get("proximity")
            if isinstance(proximity, dict) and proximity.get("level") not in {None, "clear"}:
                # Depth is only a secondary cue; never downgrade the existing
                # conservative image-size/ground-region obstacle warning.
                proximity["depth_level"] = level
                proximity["quality"] = "visual_heuristic_plus_relative_depth"


def prepare_depth_frame(frame: np.ndarray, max_side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
