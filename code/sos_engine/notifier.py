"""
Gửi cảnh báo khẩn cấp (va chạm, té ngã, ho bất thường) về thiết bị người thân.
"""

from datetime import datetime


class CaregiverNotifier:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def send_alert(self, alert_type: str, message: str) -> dict:
        payload = {
            "timestamp": datetime.now().isoformat(),
            "alert_type": alert_type,
            "message": message,
        }
        # TODO: Thay bằng requests.post(self.endpoint, json=payload, timeout=5) khi chạy thật
        print(f"[ALERT -> Caregiver] {payload}")
        return payload
