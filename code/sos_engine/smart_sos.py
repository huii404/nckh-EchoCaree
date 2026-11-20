"""
Bộ điều khiển Smart SOS Đa tầng:
- Xác minh 15–30 giây lọc báo động giả (hỏi "Bạn có ổn không?").
- Nếu người dùng nói "Tôi ổn" -> Hủy cảnh báo.
- Nếu hết thời gian chờ -> Phát còi + đọc to Hồ sơ y tế số tại chỗ + Leo thang gửi GPS cho người thân.
"""

from typing import Dict, Any, List, Optional
from .notifier import CaregiverNotifier


class SmartSOSEngine:
    def __init__(self, profile_data: Dict[str, Any], notifier: CaregiverNotifier):
        self.profile_data = profile_data
        self.notifier = notifier
        baseline = profile_data.get("lifestyle_baseline", {})
        self.verification_timeout_sec = int(baseline.get("sos_verification_timeout_sec", 20))
        self.pending_sos: Optional[Dict[str, Any]] = None

    def build_medical_summary(self) -> str:
        """Tạo câu đọc Hồ sơ y tế số ngắn gọn cho người xung quanh & người thân."""
        user = self.profile_data.get("user_profile", {})
        name = user.get("full_name", "Người dùng")
        blood = user.get("blood_type", "Chưa rõ")
        conditions = ", ".join(user.get("chronic_conditions", [])) or "Không ghi nhận"
        allergies = ", ".join(user.get("allergies", [])) or "Không ghi nhận"
        return (
            f"Cấp cứu! {name}, nhóm máu {blood}, bệnh nền: {conditions}, dị ứng: {allergies}."
        )

    def start_verification(self, trigger_reason: str, gps: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Bắt đầu đếm ngược xác minh 15–30s trước khi phát SOS."""
        self.pending_sos = {
            "status": "VERIFYING",
            "trigger_reason": trigger_reason,
            "timeout_sec": self.verification_timeout_sec,
            "gps": gps or {"lat": 0.0, "lng": 0.0},
            "prompt": f"Bạn có ổn không? Nói 'Tôi ổn' trong {self.verification_timeout_sec} giây để hủy cảnh báo.",
        }
        return self.pending_sos

    def cancel_sos(self) -> Dict[str, Any]:
        """Hủy cảnh báo khi người dùng xác nhận an toàn."""
        self.pending_sos = None
        return {"status": "CANCELLED", "message": "Đã hủy cảnh báo SOS. Ghi nhận trạng thái an toàn."}

    def escalate_sos(self) -> Dict[str, Any]:
        """Leo thang cảnh báo khi hết thời gian xác minh mà không có phản hồi."""
        if not self.pending_sos:
            return {"status": "IDLE", "message": "Không có sự cố nào đang chờ xác minh."}

        contacts: List[Dict[str, Any]] = sorted(
            self.profile_data.get("emergency_contacts_priority", []),
            key=lambda c: c.get("priority", 99),
        )
        medical_summary = self.build_medical_summary()
        payload = self.notifier.send_sos_escalation(
            trigger_reason=self.pending_sos["trigger_reason"],
            gps=self.pending_sos["gps"],
            medical_summary=medical_summary,
            contacts=contacts,
        )
        self.pending_sos = None
        return {
            "status": "ESCALATED",
            "local_alarm_text": medical_summary,
            "dispatched_payload": payload,
        }
