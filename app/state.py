from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
from time import monotonic
from typing import Any

from app.vision.navigation import choose_guidance, clean_target_phrase


class AppState:
    """Thread-safe process-local dashboard and current search state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._latest: dict[str, Any] | None = None
        self._status: dict[str, str] = {
            "backend": "starting",
            "camera": "stopped",
            "model": "not_loaded",
        }
        self._search: dict[str, Any] | None = None
        self._frame_count = 0
        self._inference_samples: deque[float] = deque(maxlen=30)
        self._frame_times: deque[float] = deque(maxlen=30)
        self._recent_activity: deque[dict[str, Any]] = deque(maxlen=30)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def set_status(self, **values: str) -> None:
        with self._lock:
            self._status.update(values)

    def reset_vision_session(self, *, clear_search: bool = False) -> None:
        """Discard frame-derived state when a camera session starts or ends."""
        with self._lock:
            self._latest = None
            if clear_search:
                self._search = None
            elif self._search:
                self._search["guidance"] = None

    def set_latest_frame(self, result: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            now = monotonic()
            self._latest = result
            self._frame_count += 1
            self._inference_samples.append(float(result.get("inference_ms", 0)))
            self._frame_times.append(now)
            detections = result.get("detections", [])
            self._recent_activity.appendleft({
                "timestamp": result["timestamp"],
                "detections": len(detections),
                "confirmed": sum(bool(item.get("confirmed")) for item in detections),
                "inference_ms": result.get("inference_ms", 0),
            })
            if self._search:
                self._search["guidance"] = choose_guidance(detections, self._search["target"])
            return {"frame_result": result, "search": dict(self._search) if self._search else None}

    def begin_search(self, target: str) -> dict[str, Any]:
        target = clean_target_phrase(target)
        with self._lock:
            self._search = {
                "search_id": f"search-{int(datetime.now().timestamp() * 1000)}",
                "target": target,
                "started_at": self._now(),
                "guidance": None,
            }
            if self._status.get("camera") == "running" and self._latest:
                self._search["guidance"] = choose_guidance(self._latest["detections"], target)
            return dict(self._search)

    def cancel_search(self, search_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            previous = self._search
            if search_id is not None and (not previous or previous["search_id"] != search_id):
                return {"cancelled": False, "search_id": search_id}
            self._search = None
            return {
                "cancelled": previous is not None,
                "search_id": previous["search_id"] if previous else None,
            }

    def _metrics(self) -> dict[str, Any]:
        inference = list(self._inference_samples)
        frame_times = list(self._frame_times)
        current_fps = 0.0
        if len(frame_times) >= 2 and frame_times[-1] > frame_times[0]:
            current_fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
        detections = self._latest.get("detections", []) if self._latest else []
        return {
            "frames_processed": self._frame_count,
            "detections_in_latest_frame": len(detections),
            "confirmed_tracks": sum(bool(item.get("confirmed")) for item in detections),
            "current_fps": round(current_fps, 1),
            "average_inference_ms": round(sum(inference) / len(inference), 1) if inference else None,
            "last_inference_ms": self._latest.get("inference_ms") if self._latest else None,
            "last_frame_at": self._latest.get("timestamp") if self._latest else None,
        }

    def snapshot(self, *, model: str) -> dict[str, Any]:
        with self._lock:
            status = {**self._status, "model": model}
            return {
                "timestamp": self._now(),
                "status": status,
                "metrics": self._metrics(),
                "latest_frame": self._latest,
                "search": dict(self._search) if self._search else None,
                "recent_activity": list(self._recent_activity),
            }
