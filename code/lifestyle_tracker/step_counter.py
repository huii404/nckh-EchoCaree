"""
Bộ kiểm tra payload, đếm bước chân, ước lượng quãng đường (km) và phát hiện nghi té ngã
từ luồng cảm biến gia tốc (Accelerometer) + GPS của điện thoại.

Đặc điểm xử lý tín hiệu (tách rời khỏi WebSocket):
1. `validate_sensor_payload()`: Kiểm tra đủ trường, ép kiểu số, từ chối NaN/Inf/bool và GPS ngoài phạm vi.
2. Lọc nhiễu trung bình trượt hàm mũ (EMA low-pass filter) + khoảng trễ tối thiểu giữa 2 bước (0.30s).
3. Chốt đơn vị gia tốc chuẩn `m/s2` (tự quy đổi nếu client gửi `"unit": "g"`).
4. Phát hiện nghi té ngã 2 pha: Va đập mạnh (>= 25 m/s²) + bất động ngắn ngay sau va đập (>= 0.6s)
   -> mới chuyển sang `FALL_SUSPECTED` (chờ xác minh SOS_VERIFY), tránh kích hoạt nhầm chỉ từ 1 mẫu nhiễu.
"""

import math
import time
from typing import Dict, Any, List, Optional, Tuple

GRAVITY_MS2 = 9.80665
VALID_UNITS = {"m/s2", "g"}


def _parse_finite_float(value: Any, field_name: str) -> Tuple[Optional[float], Optional[str]]:
    if isinstance(value, bool) or value is None:
        return None, f"Trường '{field_name}' phải là số thực hợp lệ."
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, f"Trường '{field_name}' không thể ép kiểu số."
    if not math.isfinite(num):
        return None, f"Trường '{field_name}' không chấp nhận NaN hoặc vô cực."
    return num, None


def validate_sensor_payload(payload: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Kiểm tra và chuẩn hóa 1 mẫu JSON từ điện thoại.
    Trả về `(clean_sample, None)` nếu hợp lệ, hoặc `(None, error_message)` nếu lỗi.
    """
    if not isinstance(payload, dict):
        return None, "Payload phải là một đối tượng JSON (dict)."

    clean: Dict[str, Any] = {}
    for axis in ("ax", "ay", "az"):
        if axis not in payload:
            return None, f"Thiếu trường bắt buộc '{axis}'."
        val, err = _parse_finite_float(payload[axis], axis)
        if err:
            return None, err
        clean[axis] = val

    unit_raw = str(payload.get("unit", "m/s2")).strip().lower()
    if unit_raw not in VALID_UNITS:
        return None, f"Đơn vị '{unit_raw}' không hợp lệ (chỉ hỗ trợ 'm/s2' hoặc 'g')."
    clean["unit"] = unit_raw

    if "timestamp" in payload and payload["timestamp"] is not None:
        ts, err = _parse_finite_float(payload["timestamp"], "timestamp")
        if err or (ts is not None and ts < 0):
            return None, err or "Trường 'timestamp' phải là số không âm."
        clean["timestamp"] = ts
    else:
        clean["timestamp"] = None

    has_lat = "lat" in payload and payload["lat"] is not None
    has_lng = "lng" in payload and payload["lng"] is not None
    if has_lat != has_lng:
        return None, "GPS phải gửi đủ cả 'lat' và 'lng'."

    if has_lat and has_lng:
        lat, err_lat = _parse_finite_float(payload["lat"], "lat")
        lng, err_lng = _parse_finite_float(payload["lng"], "lng")
        if err_lat:
            return None, err_lat
        if err_lng:
            return None, err_lng
        assert lat is not None and lng is not None
        if not (-90.0 <= lat <= 90.0):
            return None, f"Vĩ độ 'lat' ({lat}) nằm ngoài phạm vi [-90, 90]."
        if not (-180.0 <= lng <= 180.0):
            return None, f"Kinh độ 'lng' ({lng}) nằm ngoài phạm vi [-180, 180]."
        clean["gps"] = {"lat": lat, "lng": lng}
    else:
        clean["gps"] = None

    return clean, None


class PhoneSensorStepCounter:
    def __init__(
        self,
        stride_length_m: float = 0.65,
        step_peak_threshold: float = 11.2,
        step_reset_threshold: float = 10.3,
        fall_impact_threshold: float = 25.0,
        fall_stillness_window_sec: float = 0.60,
        min_step_interval_sec: float = 0.30,
        ema_alpha: float = 0.45,
        unit: str = "m/s2",
    ):
        self.stride_length_m = stride_length_m
        self.step_peak_threshold = step_peak_threshold
        self.step_reset_threshold = step_reset_threshold
        self.fall_impact_threshold = fall_impact_threshold
        self.fall_stillness_window_sec = fall_stillness_window_sec
        self.min_step_interval_sec = min_step_interval_sec
        self.ema_alpha = ema_alpha
        self.unit = unit

        self.total_steps = 0
        self._filtered_mag: Optional[float] = None
        self._was_above = False
        self._last_step_ts: Optional[float] = None
        self._impact_candidate_ts: Optional[float] = None
        self._impact_still_samples = 0

    def process_sample(
        self,
        ax: float,
        ay: float,
        az: float,
        timestamp_sec: Optional[float] = None,
        unit: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Xử lý từng mẫu gia tốc (ax, ay, az) theo thời gian thực."""
        active_unit = (unit or self.unit).lower()
        scale = GRAVITY_MS2 if active_unit == "g" else 1.0
        raw_mag = math.sqrt(ax * ax + ay * ay + az * az) * scale

        # 1. Lọc nhiễu EMA (low-pass) cho đếm bước chân
        if self._filtered_mag is None:
            self._filtered_mag = raw_mag
        else:
            self._filtered_mag = self.ema_alpha * raw_mag + (1.0 - self.ema_alpha) * self._filtered_mag
        filt_mag = self._filtered_mag

        now_ts = timestamp_sec if timestamp_sec is not None else time.monotonic()

        # 2. Phát hiện nghi té ngã 2 pha (không kích hoạt chỉ từ 1 mẫu va đập đơn lẻ)
        fall_suspected = False
        activity_state = "STILL"
        if raw_mag >= self.fall_impact_threshold:
            if self._impact_candidate_ts is None:
                self._impact_candidate_ts = now_ts
                self._impact_still_samples = 0
            activity_state = "IMPACT_CANDIDATE"
        elif self._impact_candidate_ts is not None:
            elapsed_since_impact = now_ts - self._impact_candidate_ts
            is_still_post_impact = 8.0 <= raw_mag <= 11.5
            if is_still_post_impact:
                self._impact_still_samples += 1
                if elapsed_since_impact >= self.fall_stillness_window_sec and self._impact_still_samples >= 2:
                    fall_suspected = True
                    activity_state = "FALL_SUSPECTED"
                    self._impact_candidate_ts = None
                    self._impact_still_samples = 0
                else:
                    activity_state = "IMPACT_CANDIDATE"
            elif elapsed_since_impact > 2.5:
                # Hết cửa sổ theo dõi nhưng người dùng vẫn cử động bình thường -> xóa nghi ngờ
                self._impact_candidate_ts = None
                self._impact_still_samples = 0

        # 3. Đếm bước chân trên tín hiệu đã lọc nhiễu + khoảng trễ tối thiểu giữa 2 bước
        enough_gap = self._last_step_ts is None or (now_ts - self._last_step_ts) >= self.min_step_interval_sec
        step_detected = False
        if filt_mag >= self.step_peak_threshold and not self._was_above and enough_gap:
            self.total_steps += 1
            step_detected = True
            self._was_above = True
            self._last_step_ts = now_ts
        elif filt_mag <= self.step_reset_threshold:
            self._was_above = False

        if activity_state == "STILL":
            if step_detected or (self._last_step_ts is not None and (now_ts - self._last_step_ts) <= 1.5):
                activity_state = "WALKING"

        return {
            "magnitude_ms2": round(raw_mag, 2),
            "filtered_magnitude_ms2": round(filt_mag, 2),
            "step_detected": step_detected,
            "total_steps": self.total_steps,
            "distance_km": round((self.total_steps * self.stride_length_m) / 1000.0, 3),
            "activity_state": activity_state,
            "fall_suspected": fall_suspected,
        }

    def process_batch(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Xử lý hàng loạt mẫu hợp lệ/lỗi; bỏ qua mẫu lỗi và thống kê số lượng."""
        last_state: Dict[str, Any] = {
            "total_steps": self.total_steps,
            "distance_km": round((self.total_steps * self.stride_length_m) / 1000.0, 3),
            "activity_state": "STILL",
            "fall_suspected": False,
        }
        any_fall = False
        rejected_count = 0
        for s in samples:
            clean, err = validate_sensor_payload(s)
            if err or clean is None:
                rejected_count += 1
                continue
            last_state = self.process_sample(
                ax=clean["ax"],
                ay=clean["ay"],
                az=clean["az"],
                timestamp_sec=clean["timestamp"],
                unit=clean["unit"],
            )
            if last_state["fall_suspected"]:
                any_fall = True
        last_state["fall_suspected"] = any_fall
        last_state["rejected_samples"] = rejected_count
        return last_state
