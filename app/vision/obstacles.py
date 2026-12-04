from __future__ import annotations

from time import monotonic
from typing import Any

from app.vision.navigation import horizontal_region


OBSTACLE_LABELS = frozenset({
    "person", "bicycle", "car", "motorcycle", "bus", "train", "truck",
    "bench", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "suitcase", "backpack", "handbag", "bottle", "dog", "cat",
})


class ObstaclePolicy:
    """Detect candidates in the central corridor and bound speech per encounter."""

    def __init__(self, near_area_ratio: float = 0.12, critical_area_ratio: float = 0.30,
                 alert_cooldown_seconds: float = 4.0, stale_hold_seconds: float = 1.5,
                 rearm_seconds: float = 3.0) -> None:
        self.near_area_ratio = near_area_ratio
        self.critical_area_ratio = critical_area_ratio
        self.alert_cooldown_seconds = alert_cooldown_seconds
        self.stale_hold_seconds = stale_hold_seconds
        self.rearm_seconds = rearm_seconds
        self._last_hazard_at: float | None = None
        self._last_alert_at = float("-inf")
        self._alerts_in_encounter = 0

    def _level(self, item, width, height):
        if width <= 0 or height <= 0:
            return "clear", 0.0
        x1, y1, x2, y2 = item["bbox"]
        box_width = max(0, min(width, x2) - max(0, x1)) / width
        box_height = max(0, min(height, y2) - max(0, y1)) / height
        area = box_width * box_height
        overlap = max(0, min(x2 / width, 0.65) - max(x1 / width, 0.35))
        in_corridor = overlap >= min(0.08, box_width * 0.60) and overlap > 0
        if not in_corridor:
            return "clear", area

        # Low boxes in the central corridor can matter even when they occupy
        # little of the image. These are visual cues, not measured distances.
        bottom = y2 / height
        low_and_prominent = bottom >= 0.83 and overlap >= 0.08 and box_height >= 0.12
        if area >= self.critical_area_ratio or low_and_prominent:
            return "critical", area
        if area >= self.near_area_ratio or (bottom >= 0.72 and overlap >= 0.04 and box_height >= 0.08):
            return "warning", area
        return "clear", area

    def evaluate(self, detections: list[dict[str, Any]], frame_size: dict[str, int]) -> dict[str, Any]:
        now = monotonic()
        width, height = frame_size.get("width", 0), frame_size.get("height", 0)
        candidates = []
        for item in detections:
            if str(item.get("label", "")).casefold() not in OBSTACLE_LABELS:
                continue
            x1, _, x2, _ = item["bbox"]
            item["region"] = horizontal_region((x1 + x2) / 2, width)
            level, area = self._level(item, width, height)
            item["obstacle"] = True
            item["proximity"] = {"level": level, "area_ratio": round(area, 3),
                                 "quality": "visual_size_heuristic"}
            if item.get("confirmed") and not item.get("predicted") and level != "clear":
                candidates.append(item)

        selected = max(
            candidates,
            key=lambda item: (item["proximity"]["level"] == "critical", item["proximity"]["area_ratio"]),
            default=None,
        )
        if self._last_hazard_at is not None and now - self._last_hazard_at >= self.rearm_seconds:
            self._alerts_in_encounter = 0
            self._last_hazard_at = None

        if selected is None:
            if self._last_hazard_at is not None and now - self._last_hazard_at <= self.stale_hold_seconds:
                return {"state": "uncertain", "alert": None,
                        "message": "Tạm mất dấu vật cản vừa thấy. Hãy kiểm tra trước khi tiếp tục."}
            return {"state": "clear", "alert": None,
                    "message": "Chưa phát hiện vật cản ở vùng giữa khung hình."}

        self._last_hazard_at = now
        level = selected["proximity"]["level"]
        label = selected["label_vi"]
        if level == "warning":
            return {"state": level, "alert": None,
                    "message": f"Camera đang theo dõi {label} ở vùng giữa khung hình."}

        message = f"Chú ý, camera thấy {label} phía trước. Hãy dừng và kiểm tra."
        alert = None
        if self._alerts_in_encounter < 2 and now - self._last_alert_at >= self.alert_cooldown_seconds:
            if self._alerts_in_encounter:
                message = f"Camera vẫn thấy {label} ở vùng giữa khung hình."
            alert = {"level": level, "track_id": selected["track_id"],
                     "label": selected["label"], "message": message}
            self._alerts_in_encounter += 1
            self._last_alert_at = now
        return {"state": level, "alert": alert, "message": message}
