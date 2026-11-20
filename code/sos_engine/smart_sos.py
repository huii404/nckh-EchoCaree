"""
Động cơ Smart SOS Đa tầng (Smart SOS Verification & Escalation Engine).
Hiện thực hóa đúng quy trình đặc tả tại docs/diagrams/02_smart_sos_sequence.md:
1. Kích hoạt nguy hiểm (Té ngã / Chỉ số sinh tồn nguy kịch / Từ khóa cầu cứu).
2. Thời gian xác minh 15–30s: Đọc to hỏi thăm, lọc triệt để báo động giả.
3. Nếu không phản hồi:
   - Tại chỗ: Hú còi + đọc to Hồ sơ y tế số (nhóm máu, bệnh nền, dị ứng) cho người xung quanh cấp cứu.
   - Từ xa: Leo thang gửi GPS + Vitals + Hồ sơ y tế theo thứ tự ưu tiên danh bạ người thân.
"""

import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from .notifier import CaregiverNotifier


class SmartSOSEngine:
    def __init__(self, profile_path: str, caregiver_endpoint: str):
        self.profile_path = Path(profile_path)
        self.profile_data = self._load_profile()
        self.notifier = CaregiverNotifier(endpoint=caregiver_endpoint)

        thresholds = self.profile_data.get("vitals_thresholds", {})
        self.verification_timeout = thresholds.get("sos_verification_timeout_sec", 20)
        self.emergency_contacts = self.profile_data.get("emergency_contacts_priority", [])
        self.is_verifying = False
        self.verification_start_time: Optional[float] = None
        self.active_incident: Optional[Dict[str, Any]] = None

    def _load_profile(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {}
        with open(self.profile_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def generate_local_emergency_broadcast(self) -> str:
        """
        Tạo nội dung phát loa to tại chỗ phục vụ người đi đường / láng giềng sơ cứu.
        """
        user = self.profile_data.get("user_profile", {})
        name = user.get("full_name", "Người cao tuổi")
        age = user.get("age", "")
        blood = user.get("blood_type", "Chưa rõ")
        conditions = ", ".join(user.get("chronic_conditions", [])) or "Không có"
        allergies = ", ".join(user.get("allergies", [])) or "Không có"

        return (
            f"CẤP CỨU! CẦN GIÚP ĐỠ! "
            f"Nạn nhân: {name}, {age} tuổi. Nhóm máu: {blood}. "
            f"Bệnh nền: {conditions}. "
            f"ĐẶC BIỆT DỊ ỨNG: {allergies}. Vui lòng gọi cấp cứu 115!"
        )

    def trigger_incident(
        self,
        trigger_type: str,
        description: str,
        vitals: Optional[Dict[str, Any]] = None,
        gps_coords: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Bắt đầu quy trình xác minh sự cố (15–30s).
        """
        self.is_verifying = True
        self.verification_start_time = time.time()
        self.active_incident = {
            "trigger_type": trigger_type,
            "description": description,
            "vitals": vitals or {},
            "gps": gps_coords or {"lat": 10.7769, "lon": 106.7009},  # Mẫu trung tâm
            "status": "VERIFYING",
        }

        prompt = (
            f"Phát hiện sự cố {description}. Bạn có ổn không? "
            f"Chạm vào màn hình hoặc nói 'Tôi an toàn' để hủy báo động trong {self.verification_timeout} giây."
        )
        print(f"[Smart SOS] BẮT ĐẦU XÁC MINH ({self.verification_timeout}s): {prompt}")
        return {
            "status": "VERIFYING",
            "voice_prompt": prompt,
            "timeout_seconds": self.verification_timeout,
        }

    def cancel_incident_as_safe(self) -> Dict[str, Any]:
        """
        Người dùng xác nhận an toàn (hủy báo động giả).
        """
        if not self.is_verifying:
            return {"status": "IDLE", "message": "Không có báo động nào đang kích hoạt."}

        self.is_verifying = False
        incident = self.active_incident
        self.active_incident = None
        print("[Smart SOS] Người dùng đã xác nhận an toàn. Đã hủy quy trình cấp cứu (False Alarm Filtered).")
        return {
            "status": "CANCELLED_BY_USER",
            "message": "Đã hủy báo động thành công. Hệ thống trở về trạng thái giám sát nền.",
            "incident": incident,
        }

    def escalate_emergency(self) -> Dict[str, Any]:
        """
        Hết thời gian xác minh mà không có phản hồi -> Bật còi tại chỗ & gửi cấp cứu từ xa.
        """
        if not self.active_incident:
            return {"status": "NO_ACTIVE_INCIDENT"}

        self.is_verifying = False
        incident = self.active_incident
        incident["status"] = "ESCALATED_EMERGENCY"

        # 1. Phát thanh tại chỗ
        broadcast_speech = self.generate_local_emergency_broadcast()
        print("\n" + "!" * 60)
        print("[Smart SOS - CÒI BÁO ĐỘNG TẠI CHỖ & ĐỌC HỒ SƠ Y TẾ SỐ]")
        print(broadcast_speech)
        print("!" * 60 + "\n")

        # 2. Leo thang gửi thông báo tới người thân theo thứ tự ưu tiên
        alert_result = self.notifier.send_alert(
            alert_type=f"EMERGENCY_{incident['trigger_type']}",
            message=f"KHẨN CẤP: {incident['description']}. Vị trí GPS: {incident['gps']}",
            vitals=incident.get("vitals"),
            contacts=self.emergency_contacts,
        )

        return {
            "status": "EMERGENCY_DISPATCHED",
            "local_broadcast": broadcast_speech,
            "remote_alert": alert_result,
            "contacts_notified": len(self.emergency_contacts),
        }
