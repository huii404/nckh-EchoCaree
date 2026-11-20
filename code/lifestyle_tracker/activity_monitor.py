"""
Phân hệ Theo dõi Lối sống & Hoạt động bên ngoài (Lifestyle & Activity Tracker).
Khung sườn tích hợp: yzhao062/pyod (BSD-2-Clause, IsolationForest / LOF).

Nâng cấp:
- Xử lý lệch giờ thức dậy qua nửa đêm (wrap-around 24h).
- Tách mức độ cảnh báo: `NORMAL` / `REMINDER` (nhắc nhẹ) / `NEEDS_CHECK` (cần người thân xác minh).
- Báo rõ `pyod_status` ("not_loaded" vs "normal" vs "anomaly"), không gắn nhãn PyOD khi chưa có model.
"""

from datetime import datetime
from typing import Dict, Any, List, Optional


class LifestyleMonitor:
    def __init__(self, baseline_config: Dict[str, Any]):
        self.typical_wakeup = baseline_config.get("typical_wakeup_time", "06:30")
        self.wakeup_grace_min = baseline_config.get("wakeup_grace_minutes", 45)
        self.typical_sleep = baseline_config.get("typical_sleep_time", "22:00")
        self.daily_goal_km = baseline_config.get("daily_distance_goal_km", 2.0)
        self.max_inactivity_min = baseline_config.get("max_daytime_inactivity_minutes", 180)
        self.pyod_model = None
        # TODO: Nạp mô hình PyOD đã train từ `models/lifestyle_pyod.pkl`

    @staticmethod
    def _time_to_minutes(hhmm: str) -> int:
        h, m = map(int, hhmm.split(":"))
        return (h * 60 + m) % 1440

    @classmethod
    def _wakeup_delay_minutes(cls, actual_hhmm: str, typical_hhmm: str) -> int:
        """Tính độ lệch giờ thức dậy (phút), xử lý vòng qua nửa đêm trong khoảng [-720, +720]."""
        diff = cls._time_to_minutes(actual_hhmm) - cls._time_to_minutes(typical_hhmm)
        if diff > 720:
            diff -= 1440
        elif diff < -720:
            diff += 1440
        return diff

    def fit_pyod_baseline(self, history_feature_matrix: List[List[float]]) -> bool:
        """Huấn luyện mô hình PyOD trên lịch sử lối sống cá nhân hóa (>= 7 ngày)."""
        if len(history_feature_matrix) < 7:
            return False
        try:
            from pyod.models.iforest import IForest  # type: ignore

            self.pyod_model = IForest(contamination=0.1, random_state=42)
            self.pyod_model.fit(history_feature_matrix)
            return True
        except ImportError:
            return False

    def evaluate_daily_activity(
        self,
        distance_km: float,
        minutes_since_last_activity: int,
        is_daytime: bool = True,
        actual_wakeup_time: Optional[str] = None,
        is_phone_charging: bool = False,
        medication_adherence_rate: float = 1.0,
    ) -> Dict[str, Any]:
        """Đánh giá mức độ vận động, giờ thức dậy, uống thuốc & mô hình PyOD (nếu đã nạp)."""
        reminders: List[str] = []
        check_alerts: List[str] = []

        # 1. Bất động ban ngày -> cần hỏi thăm xác minh
        effective_threshold = self.max_inactivity_min + (60 if is_phone_charging else 0)
        if is_daytime and minutes_since_last_activity >= effective_threshold:
            check_alerts.append(
                f"Không ghi nhận hoạt động trong {minutes_since_last_activity} phút ban ngày. Cần hỏi thăm xác minh!"
            )

        # 2. Quá giờ thức dậy quen thuộc -> cần hỏi thăm xác minh
        wakeup_delay_min = 0
        if actual_wakeup_time:
            wakeup_delay_min = self._wakeup_delay_minutes(actual_wakeup_time, self.typical_wakeup)
            if wakeup_delay_min > self.wakeup_grace_min:
                check_alerts.append(
                    f"Thức dậy trễ hơn thói quen {wakeup_delay_min} phút (chuẩn {self.typical_wakeup})."
                )

        # 3. Tỷ lệ uống thuốc thấp -> mức nhắc nhở (REMINDER), không tự kích hoạt bất thường khẩn cấp
        if medication_adherence_rate < 0.8:
            reminders.append(
                f"Tỷ lệ uống thuốc đúng giờ giảm ({int(medication_adherence_rate * 100)}%). Nhắc người bệnh & lưu ý người thân."
            )

        # 4. Đánh giá bằng mô hình PyOD (chỉ khi model thực sự đã được nạp/train)
        pyod_status = "not_loaded"
        pyod_anomaly = False
        if self.pyod_model is not None:
            features = [[distance_km, float(wakeup_delay_min), float(minutes_since_last_activity), medication_adherence_rate]]
            pred = int(self.pyod_model.predict(features)[0])
            pyod_anomaly = pred == 1
            pyod_status = "anomaly" if pyod_anomaly else "normal"
            if pyod_anomaly:
                check_alerts.append("Mô hình PyOD phát hiện sai lệch bất thường so với chuỗi thói quen nhiều ngày.")

        severity = "NEEDS_CHECK" if check_alerts else ("REMINDER" if reminders else "NORMAL")
        all_alerts = check_alerts + reminders
        progress_pct = round((distance_km / max(self.daily_goal_km, 0.1)) * 100, 1)

        return {
            "timestamp": datetime.now().isoformat(),
            "distance_km": distance_km,
            "goal_progress_pct": progress_pct,
            "wakeup_delay_min": wakeup_delay_min,
            "medication_adherence_rate": medication_adherence_rate,
            "pyod_status": pyod_status,
            "pyod_anomaly": pyod_anomaly,
            "severity": severity,
            "has_anomaly": len(check_alerts) > 0,
            "reminders": reminders,
            "alerts": all_alerts,
        }
