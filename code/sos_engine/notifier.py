"""
Bộ phát cảnh báo và thông báo khẩn cấp tới người thân và nhân viên y tế (Caregiver Notifier).
Hỗ trợ gửi thông báo đẩy (Push Notification) và phân bổ theo danh bạ ưu tiên.
"""

from datetime import datetime
from typing import Dict, Any, List, Optional


class CaregiverNotifier:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def send_alert(
        self,
        alert_type: str,
        message: str,
        vitals: Optional[Dict[str, Any]] = None,
        contacts: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Gửi cảnh báo tới máy chủ hoặc ứng dụng người thân.
        """
        payload = {
            "timestamp": datetime.now().isoformat(),
            "alert_type": alert_type,
            "message": message,
            "vitals_snapshot": vitals or {},
            "notified_contacts": contacts or [],
            "endpoint": self.endpoint,
        }
        # In production: requests.post(self.endpoint, json=payload, timeout=5)
        print(f"[ALERT -> Caregiver] [{alert_type}] {message}")
        if contacts:
            for c in contacts:
                print(f"  -> Đã gửi thông báo ưu tiên {c.get('priority')}: {c.get('name')} ({c.get('phone')})")
        return payload
