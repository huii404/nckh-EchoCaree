"""
Phân hệ Theo dõi Lối sống & Hoạt động bên ngoài (Lifestyle & Activity Tracker).
Theo dõi: số km/bước đi mỗi ngày, khung giờ thức dậy/đi ngủ, thời gian bất động ban ngày.
Phát hiện bất thường sinh hoạt để hỏi thăm sớm hoặc kích hoạt Smart SOS.
"""

from datetime import datetime
from typing import Dict, Any


class LifestyleMonitor:
    def __init__(self, baseline_config: Dict[str, Any]):
        self.typical_wakeup = baseline_config.get("typical_wakeup_time", "06:30")
        self.wakeup_grace_min = baseline_config.get("wakeup_grace_minutes", 45)
        self.daily_goal_km = baseline_config.get("daily_distance_goal_km", 2.0)
        self.max_inactivity_min = baseline_config.get("max_daytime_inactivity_minutes", 180)

    def evaluate_daily_activity(
        self,
        distance_km: float,
        minutes_since_last_activity: int,
        is_daytime: bool = True,
    ) -> Dict[str, Any]:
        """Đánh giá mức độ vận động và kiểm tra bất động bất thường."""
        alerts = []
        if is_daytime and minutes_since_last_activity >= self.max_inactivity_min:
            alerts.append(
                f"Không ghi nhận hoạt động trong {minutes_since_last_activity} phút ban ngày. Cần hỏi thăm xác minh!"
            )

        progress_pct = round((distance_km / max(self.daily_goal_km, 0.1)) * 100, 1)
        return {
            "timestamp": datetime.now().isoformat(),
            "distance_km": distance_km,
            "goal_progress_pct": progress_pct,
            "has_anomaly": len(alerts) > 0,
            "alerts": alerts,
        }
