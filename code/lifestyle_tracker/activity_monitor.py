"""
Phân hệ Theo dõi Lối sống & Hoạt động bên ngoài (Lifestyle & Activity Tracker).
Khung sườn tích hợp: yzhao062/pyod (BSD-2-Clause, IsolationForest / LOF).

Nâng cấp theo phản biện (note.txt Câu 3 & Câu 7):
- Theo dõi: số km/ngày, giờ thức dậy/ngủ, thời gian bất động ban ngày, tỷ lệ uống thuốc.
- Lọc báo động giả: phân biệt "đặt điện thoại xuống bàn/đang sạc" vs bất động bất thường.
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
        # TODO: Huấn luyện hoặc nạp mô hình PyOD (IForest / LOF) từ `models/lifestyle_pyod.pkl`
        # Tham khảo repo: https://github.com/yzhao062/pyod

    @staticmethod
    def _time_to_minutes(hhmm: str) -> int:
        h, m = map(int, hhmm.split(":"))
        return h * 60 + m

    def fit_pyod_baseline(self, history_feature_matrix: List[List[float]]) -> bool:
        """
        Huấn luyện mô hình PyOD trên lịch sử lối sống cá nhân hóa (7–14 ngày+).
        Mỗi dòng đặc trưng: [distance_km, wakeup_delay_min, max_inactive_min, med_adherence_rate]
        """
        if len(history_feature_matrix) < 7:
            return False
        try:
            from pyod.models.iforest import IForest  # type: ignore

            self.pyod_model = IForest(contamination=0.1, random_state=42)
            self.pyod_model.fit(history_feature_matrix)
            return True
        except ImportError:
            # Chạy chế độ khung sườn nếu chưa cài pyod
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
        """Đánh giá mức độ vận động, khung giờ dậy, tuân thủ thuốc & bất thường PyOD."""
        alerts: List[str] = []

        # 1. Kiểm tra bất động ban ngày (có lọc trường hợp đang cắm sạc để giảm báo nhầm)
        effective_threshold = self.max_inactivity_min + (60 if is_phone_charging else 0)
        if is_daytime and minutes_since_last_activity >= effective_threshold:
            alerts.append(
                f"Không ghi nhận hoạt động trong {minutes_since_last_activity} phút ban ngày. Cần hỏi thăm xác minh!"
            )

        # 2. Kiểm tra quá giờ thức dậy quen thuộc
        wakeup_delay_min = 0
        if actual_wakeup_time:
            wakeup_delay_min = self._time_to_minutes(actual_wakeup_time) - self._time_to_minutes(self.typical_wakeup)
            if wakeup_delay_min > self.wakeup_grace_min:
                alerts.append(
                    f"Thức dậy trễ hơn thói quen {wakeup_delay_min} phút (chuẩn {self.typical_wakeup})."
                )

        # 3. Kiểm tra tỷ lệ tuân thủ uống thuốc
        if medication_adherence_rate < 0.8:
            alerts.append(
                f"Tỷ lệ uống thuốc đúng giờ giảm ({int(medication_adherence_rate * 100)}%). Cần người thân lưu ý."
            )

        # 4. Đánh giá bằng mô hình PyOD (nếu đã được train)
        pyod_anomaly = False
        if self.pyod_model is not None:
            features = [[distance_km, float(wakeup_delay_min), float(minutes_since_last_activity), medication_adherence_rate]]
            pred = int(self.pyod_model.predict(features)[0])
            if pred == 1:
                pyod_anomaly = True
                alerts.append("Mô hình PyOD phát hiện sai lệch bất thường so với chuỗi thói quen nhiều ngày.")

        progress_pct = round((distance_km / max(self.daily_goal_km, 0.1)) * 100, 1)
        return {
            "timestamp": datetime.now().isoformat(),
            "distance_km": distance_km,
            "goal_progress_pct": progress_pct,
            "wakeup_delay_min": wakeup_delay_min,
            "medication_adherence_rate": medication_adherence_rate,
            "pyod_anomaly": pyod_anomaly,
            "has_anomaly": len(alerts) > 0,
            "alerts": alerts,
        }
