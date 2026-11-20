"""
Gửi cảnh báo khẩn cấp (Smart SOS, bất thường lối sống, nhắc uống thuốc) về Web/App người giám hộ.
"""

from datetime import datetime
from typing import Dict, Any, List, Optional


class CaregiverNotifier:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def send_alert(self, alert_type: str, message: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "alert_type": alert_type,
            "message": message,
            "extra": extra or {},
        }
        # TODO: Thay bằng requests.post(self.endpoint, json=payload, timeout=5) khi chạy server thật
        print(f"[ALERT -> Caregiver] {payload}")
        return payload

    def send_sos_escalation(
        self,
        trigger_reason: str,
        gps: Dict[str, float],
        medical_summary: str,
        contacts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Gửi gói tin SOS kèm GPS & Hồ sơ y tế số theo thứ tự ưu tiên người thân."""
        return self.send_alert(
            alert_type="SMART_SOS_ESCALATED",
            message=f"Kích hoạt SOS ({trigger_reason}). {medical_summary}",
            extra={
                "gps": gps,
                "priority_contacts": contacts,
            },
        )
