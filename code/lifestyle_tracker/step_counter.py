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
MAX_SENSOR_AXIS_VALUE = 1000.0  # m/s²; rejects corrupted/hostile values before downstream math.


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
        if val is None or abs(val) > MAX_SENSOR_AXIS_VALUE:
            return None, f"Trường '{axis}' vượt giới hạn vật lý cho phép."
        clean[axis] = val

    raw_unit = payload.get("unit", "m/s2")
    unit_raw = "m/s2" if raw_unit is None else str(raw_unit).strip().lower()
    if unit_raw in {"m/s²", "m/s^2", "ms2"}:
        unit_raw = "m/s2"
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
        adaptive_threshold: bool = True,
        min_step_prominence: float = 1.0,
        fall_max_window_sec: float = 2.5,
    ):
        unit_norm = str(unit).strip().lower()
        if unit_norm in {"m/s²", "m/s^2", "ms2"}:
            unit_norm = "m/s2"
        if unit_norm not in VALID_UNITS:
            raise ValueError(f"Đơn vị '{unit}' không hợp lệ (chỉ hỗ trợ 'm/s2' hoặc 'g').")

        self.stride_length_m = stride_length_m
        self.step_peak_threshold = step_peak_threshold
        self.step_reset_threshold = step_reset_threshold
        self.fall_impact_threshold = fall_impact_threshold
        self.fall_stillness_window_sec = fall_stillness_window_sec
        self.min_step_interval_sec = min_step_interval_sec
        self.ema_alpha = ema_alpha
        self.unit = unit_norm
        self.adaptive_threshold = adaptive_threshold
        self.min_step_prominence = min_step_prominence
        self.fall_max_window_sec = fall_max_window_sec

        self.total_steps = 0
        self._filtered_mag: Optional[float] = None
        self._was_above = False
        self._last_step_ts: Optional[float] = None
        self._impact_candidate_ts: Optional[float] = None
        self._impact_still_samples = 0
        self._baseline_mag = GRAVITY_MS2
        self._recent_valley_mag = GRAVITY_MS2
        self._last_sample_ts: Optional[float] = None
        self._post_impact_active_samples = 0

    def reset(self) -> None:
        """Đặt lại toàn bộ bộ đếm bước, bộ lọc EMA và trạng thái phát hiện té ngã."""
        self.total_steps = 0
        self._filtered_mag = None
        self._was_above = False
        self._last_step_ts = None
        self._impact_candidate_ts = None
        self._impact_still_samples = 0
        self._baseline_mag = GRAVITY_MS2
        self._recent_valley_mag = GRAVITY_MS2
        self._last_sample_ts = None
        self._post_impact_active_samples = 0

    def process_sample(
        self,
        ax: float,
        ay: float,
        az: float,
        timestamp_sec: Optional[float] = None,
        unit: Optional[str] = None,
        count_steps: bool = True,
    ) -> Dict[str, Any]:
        """Xử lý từng mẫu gia tốc (ax, ay, az) theo thời gian thực."""
        raw_unit = unit if unit is not None else self.unit
        active_unit = str(raw_unit).strip().lower()
        if active_unit in {"m/s²", "m/s^2", "ms2"}:
            active_unit = "m/s2"
        if active_unit not in VALID_UNITS:
            raise ValueError(f"Đơn vị '{raw_unit}' không hợp lệ (chỉ hỗ trợ 'm/s2' hoặc 'g').")

        scale = GRAVITY_MS2 if active_unit == "g" else 1.0
        raw_mag = math.sqrt(ax * ax + ay * ay + az * az) * scale
        if not math.isfinite(raw_mag):
            return {
                "magnitude_ms2": 0.0,
                "filtered_magnitude_ms2": round(self._filtered_mag or GRAVITY_MS2, 2),
                "step_detected": False,
                "total_steps": self.total_steps,
                "distance_km": round((self.total_steps * self.stride_length_m) / 1000.0, 3),
                "activity_state": "STILL",
                "fall_suspected": False,
            }

        now_ts = float(timestamp_sec) if timestamp_sec is not None else time.monotonic()

        # Bảo vệ khi client kết nối lại hoặc đồng hồ timestamp lùi về trước
        if self._last_sample_ts is not None and now_ts < self._last_sample_ts:
            self._last_step_ts = None
            self._filtered_mag = None
            self._was_above = False
            self._impact_candidate_ts = None
            self._impact_still_samples = 0
            self._post_impact_active_samples = 0
            self._baseline_mag = GRAVITY_MS2
            self._recent_valley_mag = GRAVITY_MS2
            self._last_sample_ts = None

        dt = 0.1 if self._last_sample_ts is None else (now_ts - self._last_sample_ts)
        self._last_sample_ts = now_ts

        # 1. Lọc nhiễu EMA theo khoảng thời gian dt (low-pass) cho đếm bước chân
        if self.ema_alpha >= 1.0:
            self._filtered_mag = raw_mag
        elif self._filtered_mag is None or dt > 1.0:
            self._filtered_mag = raw_mag
            self._recent_valley_mag = min(raw_mag, GRAVITY_MS2)
            if raw_mag < self.fall_impact_threshold:
                self._baseline_mag = min(max(raw_mag, 8.0), 16.0)
        else:
            dt_clamped = min(max(dt, 0.01), 0.30)
            alpha_eff = 1.0 - (1.0 - self.ema_alpha) ** (dt_clamped / 0.1)
            self._filtered_mag = alpha_eff * raw_mag + (1.0 - alpha_eff) * self._filtered_mag
        filt_mag = self._filtered_mag

        if self.ema_alpha < 1.0 and raw_mag < self.fall_impact_threshold:
            clamped_bg = min(max(raw_mag, 8.0), 16.0)
            dt_bg = min(max(dt, 0.01), 0.30)
            bg_alpha = 1.0 - (1.0 - 0.08) ** (dt_bg / 0.1)
            self._baseline_mag = bg_alpha * clamped_bg + (1.0 - bg_alpha) * self._baseline_mag
            self._recent_valley_mag = min(self._recent_valley_mag, filt_mag)

        # 2. Phát hiện nghi té ngã 2 pha (kiểm tra timeout và vận động tích cực trước khi chốt bất động)
        fall_suspected = False
        activity_state = "STILL"
        is_impact_spike = raw_mag >= self.fall_impact_threshold

        if is_impact_spike:
            # A later impact starts a fresh confirmation window; never reuse an
            # earlier candidate's elapsed time after another movement/impact.
            self._impact_candidate_ts = now_ts
            self._impact_still_samples = 0
            self._post_impact_active_samples = 0
            activity_state = "IMPACT_CANDIDATE"
        elif self._impact_candidate_ts is not None:
            elapsed_since_impact = now_ts - self._impact_candidate_ts
            if elapsed_since_impact < 0 or elapsed_since_impact > self.fall_max_window_sec:
                # Hết cửa sổ theo dõi -> hủy ứng viên va đập cũ
                self._impact_candidate_ts = None
                self._impact_still_samples = 0
                self._post_impact_active_samples = 0
            elif 8.0 <= raw_mag <= 11.5:
                self._impact_still_samples += 1
                if elapsed_since_impact >= self.fall_stillness_window_sec and self._impact_still_samples >= 2:
                    fall_suspected = True
                    activity_state = "FALL_SUSPECTED"
                    self._impact_candidate_ts = None
                    self._impact_still_samples = 0
                    self._post_impact_active_samples = 0
                    self._was_above = False
                else:
                    activity_state = "IMPACT_CANDIDATE"
            else:
                # Vận động tích cực sau va đập (nhặt điện thoại / tiếp tục đi) -> hủy bất động & xóa nghi ngờ
                self._post_impact_active_samples += 1
                self._impact_still_samples = 0
                if self._post_impact_active_samples >= 2 or (elapsed_since_impact > 0.35 and raw_mag >= 11.8):
                    self._impact_candidate_ts = None
                    self._post_impact_active_samples = 0
                else:
                    activity_state = "IMPACT_CANDIDATE"

        # 3. Đếm bước chân trên tín hiệu đã lọc + ngưỡng thích nghi + độ nổi bật (prominence) + chặn xung va đập
        if self.adaptive_threshold and self.ema_alpha < 1.0:
            dyn_peak = max(self.step_peak_threshold - 0.85, self._baseline_mag + 0.55)
            dyn_reset = max(self.step_reset_threshold - 0.50, self._baseline_mag - 0.10)
            prominence_ok = (filt_mag - self._recent_valley_mag) >= self.min_step_prominence
        else:
            dyn_peak = self.step_peak_threshold
            dyn_reset = self.step_reset_threshold
            prominence_ok = True

        enough_gap = self._last_step_ts is None or (now_ts - self._last_step_ts) >= self.min_step_interval_sec
        step_detected = False
        if (
            count_steps
            and
            not is_impact_spike
            and filt_mag >= dyn_peak
            and prominence_ok
            and not self._was_above
            and enough_gap
        ):
            self.total_steps += 1
            step_detected = True
            self._was_above = True
            self._last_step_ts = now_ts
            self._recent_valley_mag = filt_mag
        elif filt_mag <= dyn_reset:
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
