"""
Bộ điều khiển Smart SOS Đa tầng (Quản lý đếm ngược xác minh ở Backend):
- Xác minh 15–30 giây lọc báo động giả (hỏi "Bạn có ổn không?").
- Lưu thời điểm bắt đầu (started_at) và hết hạn (expires_at) ở backend.
- Chỉ tự động leo thang khi hết thời gian chờ (trừ khi người giám hộ ép leo thang thủ công với force=True).
"""

import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union

from .notifier import CaregiverNotifier


class SmartSOSEngine:
    DEFAULT_TIMEOUT_SEC = 20.0
    MIN_TIMEOUT_SEC = 15.0
    MAX_TIMEOUT_SEC = 30.0

    def __init__(
        self,
        profile_data: Dict[str, Any],
        notifier: CaregiverNotifier,
        verification_timeout_sec: Optional[float] = None,
        enforce_timeout_bounds: bool = True,
    ):
        self.profile_data = profile_data or {}
        self.notifier = notifier
        self.enforce_timeout_bounds = bool(enforce_timeout_bounds)
        self.verification_timeout_sec: Union[int, float] = self._resolve_timeout(
            verification_timeout_sec=verification_timeout_sec,
            profile_data=self.profile_data,
            enforce_bounds=self.enforce_timeout_bounds,
        )
        self._lock = threading.RLock()
        self.pending_sos: Optional[Dict[str, Any]] = None
        self._started_monotonic: Optional[float] = None

    @classmethod
    def _resolve_timeout(
        cls,
        verification_timeout_sec: Optional[float],
        profile_data: Dict[str, Any],
        enforce_bounds: bool,
    ) -> Union[int, float]:
        baseline = profile_data.get("lifestyle_baseline", {}) if isinstance(profile_data, dict) else {}
        raw: Any = verification_timeout_sec
        if raw is None:
            raw = baseline.get("sos_verification_timeout_sec")
        if raw is None:
            raw = os.getenv("SOS_VERIFY_TIMEOUT_SEC")
        if raw is None:
            val = cls.DEFAULT_TIMEOUT_SEC
        else:
            if isinstance(raw, bool):
                val = cls.DEFAULT_TIMEOUT_SEC
            else:
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    val = cls.DEFAULT_TIMEOUT_SEC
                if not math.isfinite(val) or val <= 0.0:
                    val = cls.DEFAULT_TIMEOUT_SEC

        if enforce_bounds:
            val = min(cls.MAX_TIMEOUT_SEC, max(cls.MIN_TIMEOUT_SEC, val))
        else:
            val = max(0.01, val)

        return int(val) if val.is_integer() else float(val)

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

    def _remaining_exact(self) -> float:
        if not self.pending_sos or self._started_monotonic is None:
            return 0.0
        if self.pending_sos.get("status") != "VERIFYING":
            return 0.0
        deadline = self._started_monotonic + float(self.verification_timeout_sec)
        return max(0.0, deadline - time.monotonic())

    def start_verification(
        self,
        trigger_reason: str,
        gps: Optional[Dict[str, float]] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Bắt đầu đếm ngược xác minh 15–30s ở backend trước khi phát SOS."""
        with self._lock:
            if (
                not reset
                and self.pending_sos
                and self.pending_sos.get("status") == "VERIFYING"
                and self._remaining_exact() > 0.0
            ):
                if gps is not None:
                    self.pending_sos["gps"] = gps
                return self.get_state() or {}

            if not reset and self.pending_sos and self.pending_sos.get("status") == "ESCALATED":
                return self.get_state() or {}
            if (
                not reset
                and self.pending_sos
                and self.pending_sos.get("status") == "VERIFYING"
                and self._remaining_exact() <= 0.0
            ):
                return self.get_state() or {}

            now_mono = time.monotonic()
            now_utc = datetime.now(timezone.utc)
            expires_utc = now_utc + timedelta(seconds=float(self.verification_timeout_sec))

            self._started_monotonic = now_mono
            self.pending_sos = {
                "status": "VERIFYING",
                "trigger_reason": trigger_reason,
                "timeout_sec": self.verification_timeout_sec,
                "gps": gps,
                "prompt": f"Bạn có ổn không? Nói 'Tôi ổn' trong {self.verification_timeout_sec} giây để hủy cảnh báo.",
                "started_at": now_utc.isoformat(),
                "expires_at": expires_utc.isoformat(),
            }
            return self.get_state() or {}

    def get_remaining_sec(self) -> int:
        """Tính số giây còn lại của phiên xác minh hiện tại (làm tròn lên để không hết hạn sớm)."""
        with self._lock:
            rem_exact = self._remaining_exact()
            return 0 if rem_exact <= 0.0 else int(math.ceil(rem_exact))

    def get_state(self) -> Optional[Dict[str, Any]]:
        """Trả về trạng thái SOS hiện tại kèm remaining_sec đồng bộ với backend."""
        with self._lock:
            if not self.pending_sos:
                return None
            state = dict(self.pending_sos)
            if state.get("status") == "VERIFYING":
                rem_exact = self._remaining_exact()
                state["remaining_sec"] = 0 if rem_exact <= 0.0 else int(math.ceil(rem_exact))
                state["is_expired"] = rem_exact <= 0.0
            else:
                state["remaining_sec"] = 0
                state["is_expired"] = False
            return state

    def cancel_sos(self) -> Dict[str, Any]:
        """Hủy cảnh báo khi người dùng xác nhận an toàn."""
        with self._lock:
            self.pending_sos = None
            self._started_monotonic = None
            return {"status": "CANCELLED", "message": "Đã hủy cảnh báo SOS. Ghi nhận trạng thái an toàn."}

    @staticmethod
    def _safe_priority_key(contact: Dict[str, Any]) -> int:
        try:
            return int(contact.get("priority", 99))
        except (TypeError, ValueError):
            return 99

    def escalate_sos(self, force: bool = False) -> Dict[str, Any]:
        """
        Leo thang cảnh báo khi hết thời gian xác minh (hoặc khi người giám hộ ép leo thang force=True).
        """
        with self._lock:
            if not self.pending_sos:
                return {"status": "IDLE", "message": "Không có sự cố nào đang chờ xác minh."}

            if self.pending_sos.get("status") == "ESCALATED" and not force:
                return {
                    "status": "ESCALATED",
                    "already_escalated": True,
                    "local_alarm_text": self.pending_sos.get("local_alarm_text") or self.build_medical_summary(),
                    "dispatched_payload": self.pending_sos.get("dispatched_payload"),
                }

            remaining = self.get_remaining_sec()
            if not force and remaining > 0:
                return {
                    "status": "VERIFYING",
                    "remaining_sec": remaining,
                    "message": f"Chưa hết thời gian xác minh ({remaining}s còn lại). Không thể tự động leo thang sớm.",
                }

            contacts: List[Dict[str, Any]] = sorted(
                self.profile_data.get("emergency_contacts_priority") or [],
                key=self._safe_priority_key,
            )
            medical_summary = self.build_medical_summary()
            payload = self.notifier.send_sos_escalation(
                trigger_reason=self.pending_sos["trigger_reason"],
                gps=self.pending_sos.get("gps") or {"lat": 0.0, "lng": 0.0},
                medical_summary=medical_summary,
                contacts=contacts,
            )
            self.pending_sos["status"] = "ESCALATED"
            self.pending_sos["escalated_at"] = datetime.now(timezone.utc).isoformat()
            self.pending_sos["local_alarm_text"] = medical_summary
            self.pending_sos["dispatched_payload"] = payload
            self._started_monotonic = None
            return {
                "status": "ESCALATED",
                "local_alarm_text": medical_summary,
                "dispatched_payload": payload,
            }
