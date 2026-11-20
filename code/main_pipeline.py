"""
Bộ điều phối trung tâm (Orchestrator) cho hệ thống hỗ trợ người khiếm thị
theo định hướng Web – App – Theo dõi Lối sống & Smart SOS.
"""

import json
from pathlib import Path
from map_vision.drift_detector import check_map_drift
from lifestyle_tracker.activity_monitor import LifestyleMonitor
from sos_engine.notifier import CaregiverNotifier


class BlindAssistPipeline:
    def __init__(self, config_path: str, map_path: str, caregiver_endpoint: str):
        self.map_path = map_path
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.lifestyle = LifestyleMonitor(config.get("lifestyle_baseline", {}))
        self.notifier = CaregiverNotifier(endpoint=caregiver_endpoint)

    def handle_voice_navigation(self, command_text: str) -> str:
        """Luồng định hướng: nhận lệnh giọng nói và đối chiếu bản đồ."""
        drift_result = check_map_drift(self.map_path, current_frame=None)
        if drift_result["has_drift"]:
            return f"Cảnh báo: {drift_result['message']}"
        return f"Đã nhận lệnh '{command_text}'. Lối đi an toàn."

    def check_lifestyle_status(self, distance_km: float, inactive_minutes: int) -> dict:
        """Luồng theo dõi lối sống: km/ngày, khung giờ sinh hoạt & phát hiện bất thường."""
        status = self.lifestyle.evaluate_daily_activity(distance_km, inactive_minutes)
        if status["has_anomaly"]:
            self.notifier.send_alert(
                alert_type="LIFESTYLE_ANOMALY",
                message="; ".join(status["alerts"]),
            )
        return status

    def handle_fall_or_sos(self, trigger_reason: str):
        """Kích hoạt Smart SOS sau khi hết thời gian xác minh 15–30s."""
        self.notifier.send_alert(
            alert_type="SMART_SOS",
            message=f"Kích hoạt SOS ({trigger_reason}). Gửi GPS & Hồ sơ y tế số theo thứ tự ưu tiên.",
        )


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    app = BlindAssistPipeline(
        config_path=str(base / "configs" / "medical_profile_sample.json"),
        map_path=str(base / "train_data" / "raw" / "indoor_maps" / "sample_map.json"),
        caregiver_endpoint="https://api.example.com/alerts",
    )
    print(app.handle_voice_navigation("Tìm đường ra cửa"))
    print(app.check_lifestyle_status(distance_km=1.4, inactive_minutes=30))
