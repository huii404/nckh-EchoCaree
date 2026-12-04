from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class _Track:
    track_id: int
    label: str
    bbox: tuple[float, float, float, float]
    confidence: float
    hits: int = 1
    missed: int = 0
    consecutive_hits: int = 1
    velocity: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _predicted_bbox(track: _Track) -> tuple[float, float, float, float]:
    steps = min(track.missed + 1, 3)
    return tuple(value + velocity * steps for value, velocity in zip(track.bbox, track.velocity))


def _center_distance_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    scale = max(1.0, (((aw * ah) ** 0.5) + ((bw * bh) ** 0.5)) / 2)
    return (((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5) / scale


class GreedyTracker:
    """Class-aware IoU/centroid tracker with short motion prediction."""

    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 6,
                 confirm_hits: int = 2, ema_alpha: float = 0.65) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.confirm_hits = confirm_hits
        self.ema_alpha = min(1.0, max(0.05, ema_alpha))
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates = []
        for track_id, track in self._tracks.items():
            predicted = _predicted_bbox(track)
            for index, detection in enumerate(detections):
                if track.label != detection["label"]:
                    continue
                box = tuple(float(value) for value in detection["bbox"])
                candidates.append((max(_iou(track.bbox, box), _iou(predicted, box)),
                                   _center_distance_ratio(predicted, box), track_id, index))
        candidates.sort(reverse=True)

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        assignments: dict[int, int] = {}
        for overlap, distance, track_id, index in candidates:
            if ((overlap < self.iou_threshold and distance > 1.5) or
                    track_id in used_tracks or index in used_detections):
                continue
            used_tracks.add(track_id)
            used_detections.add(index)
            assignments[index] = track_id

        for track_id, track in list(self._tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self._tracks[track_id]

        for index, detection in enumerate(detections):
            raw_box = tuple(float(value) for value in detection["bbox"])
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = _Track(track_id, detection["label"], raw_box,
                                                 detection["confidence"])
            else:
                track = self._tracks[track_id]
                previous = track.bbox
                alpha = self.ema_alpha
                track.bbox = tuple(alpha * new + (1 - alpha) * old
                                   for old, new in zip(previous, raw_box))
                measured_velocity = tuple(new - old for old, new in zip(previous, raw_box))
                track.velocity = tuple(0.5 * old + 0.5 * new
                                       for old, new in zip(track.velocity, measured_velocity))
                track.confidence = detection["confidence"]
                track.hits += 1
                gap = track.missed
                track.consecutive_hits = track.consecutive_hits + 1 if gap == 0 else 1
                if gap:
                    track.velocity = (0.0, 0.0, 0.0, 0.0)
                track.missed = 0

            track = self._tracks[track_id]
            detection["track_id"] = track_id
            detection["confirmed"] = track.consecutive_hits >= self.confirm_hits
            detection["track_hits"] = track.consecutive_hits
            detection["bbox_raw"] = list(raw_box)
            detection["bbox"] = [round(value, 1) for value in track.bbox]
            detection["track_missed"] = 0

        # Keep unmatched tracks internally for short-occlusion reacquisition,
        # but never emit predicted boxes as if YOLO had detected them this frame.
        return detections
