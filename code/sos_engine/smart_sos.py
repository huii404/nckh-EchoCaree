"""
Bộ điều khiển Smart SOS Đa tầng (Quản lý đếm ngược xác minh ở Backend):
- Xác minh 15–30 giây lọc báo động giả (hỏi "Bạn có ổn không?").
- Lưu thời điểm bắt đầu (started_at) và hết hạn (expires_at) ở backend.
- Chỉ tự động leo thang khi hết thời gian chờ (trừ khi người giám hộ ép leo thang thủ công với force=True).
"""

import time
from typing import Dict, Any, List, Optional
from .notifier import CaregiverNotifier


class SmartSOSEngine:
    def __init__(self, profile_data: Dict[str, Any], notifier: CaregiverNotifier):
        self.profile_data = profile_data
        self.notifier = notifier
        baseline = profile_data.get("lifestyle_baseline", {})
        self.verification_timeout_sec = int(baseline.get("sos_verification_timeout_sec", 20))
        self.pending_sos: Optional[Dict[str, Any]] = None
        self._started_monotonic: Optional[float] = None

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
        """Bắt đầu đếm ngược xác minh 15–30s ở backend trước khi phát SOS."""
        self._started_monotonic = time.monotonic()
        self.pending_sos = {
            "status": "VERIFYING",
            "trigger_reason": trigger_reason,
            "timeout_sec": self.verification_timeout_sec,
            "gps": gps,
            "prompt": f"Bạn có ổn không? Nói 'Tôi ổn' trong {self.verification_timeout_sec} giây để hủy cảnh báo.",
        }
        return self.get_state() or {}

    def get_remaining_sec(self) -> int:
        """Tính số giây còn lại của phiên xác minh hiện tại."""
        if not self.pending_sos or self._started_monotonic is None:
            return 0
        if self.pending_sos.get("status") != "VERIFYING":
            return 0
        elapsed = time.monotonic() - self._started_monotonic
        return max(0, int(round(self.verification_timeout_sec - elapsed)))

    def get_state(self) -> Optional[Dict[str, Any]]:
        """Trả về trạng thái SOS hiện tại kèm remaining_sec đồng bộ với backend."""
        if not self.pending_sos:
            return None
        state = dict(self.pending_sos)
        if state["status"] == "VERIFYING":
            state["remaining_sec"] = self.get_remaining_sec()
            state["is_expired"] = state["remaining_sec"] <= 0
        else:
            state["remaining_sec"] = 0
            state["is_expired"] = False
        return state

    def cancel_sos(self) -> Dict[str, Any]:
        """Hủy cảnh báo khi người dùng xác nhận an toàn."""
        self.pending_sos = None
        self._started_monotonic = None
        return {"status": "CANCELLED", "message": "Đã hủy cảnh báo SOS. Ghi nhận trạng thái an toàn."}

    def escalate_sos(self, force: bool = False) -> Dict[str, Any]:
        """
        Leo thang cảnh báo khi hết thời gian xác minh (hoặc khi người giám hộ ép leo thang force=True).
        """
        if not self.pending_sos:
            return {"status": "IDLE", "message": "Không có sự cố nào đang chờ xác minh."}

        remaining = self.get_remaining_sec()
        if not force and remaining > 0:
            return {
                "status": "VERIFYING",
                "remaining_sec": remaining,
                "message": f"Chưa hết thời gian xác minh ({remaining}s còn lại). Không thể tự động leo thang sớm.",
            }

        contacts: List[Dict[str, Any]] = sorted(
            self.profile_data.get("emergency_contacts_priority", []),
            key=lambda c: c.get("priority", 99),
        )
        medical_summary = self.build_medical_summary()
        payload = self.notifier.send_sos_escalation(
            trigger_reason=self.pending_sos["trigger_reason"],
            gps=self.pending_sos.get("gps") or {"lat": 0.0, "lng": 0.0},
            medical_summary=medical_summary,
            contacts=contacts,
        )
        self.pending_sos["status"] = "ESCALATED"
        self._started_monotonic = None
        return {
            "status": "ESCALATED",
            "local_alarm_text": medical_summary,
            "dispatched_payload": payload,
        }
