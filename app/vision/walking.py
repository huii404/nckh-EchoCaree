from time import monotonic

import cv2
import numpy as np


class WalkingGuidance:
    """Confirm a corridor observation across fresh depth frames."""

    def __init__(self):
        self.previous = None
        self.anchor = None
        self.still = 0
        self.candidate = None
        self.hits = 0
        self.last_frame_at = None

    def observe(self, frame):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 64))
        previous, self.previous = self.previous, gray
        now = monotonic()
        gap = self.last_frame_at is None or now - self.last_frame_at > 4
        self.last_frame_at = now
        moving = (
            gap or previous is None or self.anchor is None
            or float(cv2.absdiff(previous, gray).mean()) > 5
            or float(cv2.absdiff(self.anchor, gray).mean()) > 7
        )
        if moving or gray.std() < 8:
            self.anchor = gray
            self.still = 0
            self.candidate, self.hits = None, 0
        else:
            self.still += 1
        return self.still >= 2

    def confirm(self, depth, hazard):
        if hazard == "uncertain":
            self.candidate, self.hits = None, 0
            return "checking"
        if depth is not None:
            decision = self._decision(depth, hazard)
            self.hits = self.hits + 1 if decision == self.candidate else 1
            self.candidate = decision
        if hazard != "clear" and self.candidate == "continue":
            self.candidate, self.hits = None, 0
        if hazard == "clear" and self.candidate in {"left", "right"}:
            self.candidate, self.hits = None, 0
        return self.candidate if self.hits >= 3 else "checking"

    @staticmethod
    def _decision(depth, hazard):
        if depth.ndim != 2 or not depth.size or not np.isfinite(depth).all():
            return "checking"
        grid = cv2.resize(depth, (60, 40), interpolation=cv2.INTER_AREA)
        low, high = np.percentile(grid, [15, 90])
        if high - low < 1e-6:
            return "checking"
        threshold = low + 0.65 * (high - low)
        left, center, right = [
            float((grid[18:32, start:end] > threshold).mean())
            for start, end in ((6, 20), (21, 39), (40, 54))
        ]
        if center <= 0.10 and hazard == "clear" and WalkingGuidance._ground_profile(grid):
            return "continue"
        if center >= 0.30 and hazard in {"warning", "critical"}:
            if left <= 0.10 and right - left >= 0.15:
                return "left"
            if right <= 0.10 and left - right >= 0.15:
                return "right"
        return "checking"

    @staticmethod
    def _ground_profile(grid):
        # A visible floor should get progressively nearer toward the bottom.
        # Estimate scale from the corridor itself so nearby side objects cannot
        # hide a central depth discontinuity behind the global threshold.
        corridor = grid[18:36, 21:39]
        bands = np.stack(np.split(corridor, 3))
        medians = np.median(bands, axis=(1, 2))
        span = float(medians[-1] - medians[0])
        if span <= 1e-6 or np.any(np.diff(medians) < 0.15 * span):
            return False
        rows = np.median(corridor, axis=1)
        if np.any(np.abs(np.diff(rows)) > 0.25 * span):
            return False
        return float((np.abs(corridor - rows[:, None]) > 0.25 * span).mean()) <= 0.05
