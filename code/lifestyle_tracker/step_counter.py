"""
Bộ đếm bước chân, ước lượng quãng đường (km) và phát hiện té ngã cơ bản
từ luồng dữ liệu cảm biến gia tốc (Accelerometer) của điện thoại gửi qua WebSocket.
Giải quyết bài toán (note.txt Câu 4 & Câu 8).
"""

import math
from typing import Dict, Any, List


class PhoneSensorStepCounter:
    """
    Khung sườn xử lý tín hiệu gia tốc 3 trục (ax, ay, az - đơn vị m/s^2 hoặc g)
    stream từ điện thoại qua WebSocket về Laptop.
    """

    def __init__(self, stride_length_m: float = 0.65, step_peak_threshold: float = 11.2, fall_impact_threshold: float = 25.0):
        self.stride_length_m = stride_length_m
        self.step_peak_threshold = step_peak_threshold  # ~1.14g nếu đơn vị m/s^2
        self.fall_impact_threshold = fall_impact_threshold  # ~2.5g+ va đập mạnh
        self.total_steps = 0
        self._last_mag = 9.81
        self._was_above = False

    def process_sample(self, ax: float, ay: float, az: float) -> Dict[str, Any]:
        """Xử lý từng mẫu gia tốc (ax, ay, az) theo thời gian thực."""
        magnitude = math.sqrt(ax * ax + ay * ay + az * az)
        fall_suspected = magnitude >= self.fall_impact_threshold

        # Peak detection đơn giản (khung sườn)
        # TODO: Bổ sung bộ lọc thông thấp (Low-pass filter) & khoảng trễ tối thiểu 300ms/bước
        step_detected = False
        if magnitude >= self.step_peak_threshold and not self._was_above:
            self.total_steps += 1
            step_detected = True
            self._was_above = True
        elif magnitude < self.step_peak_threshold * 0.92:
            self._was_above = False

        self._last_mag = magnitude
        return {
            "magnitude": round(magnitude, 2),
            "step_detected": step_detected,
            "total_steps": self.total_steps,
            "distance_km": round((self.total_steps * self.stride_length_m) / 1000.0, 3),
            "fall_suspected": fall_suspected,
        }

    def process_batch(self, samples: List[Dict[str, float]]) -> Dict[str, Any]:
        """Xử lý hàng loạt mẫu từ file CSV/JSON (UCI HAR / WISDM / SisFall / log điện thoại)."""
        last_state = {"total_steps": self.total_steps, "distance_km": 0.0, "fall_suspected": False}
        any_fall = False
        for s in samples:
            last_state = self.process_sample(s.get("ax", 0.0), s.get("ay", 0.0), s.get("az", 9.81))
            if last_state["fall_suspected"]:
                any_fall = True
        last_state["fall_suspected"] = any_fall
        return last_state
