"""
Bộ phân phối chính sách cảnh báo dùng chung cho EchoCaree (Alert Policy Router).
Hỗ trợ:
- Chuẩn hóa mức độ INFO / WARNING / CRITICAL (tương thích ngược level safe / warn / danger).
- Chống gửi lặp (dedupe/cooldown) theo (alert_type, source, severity) trong cửa sổ thời gian.
- Theo dõi trạng thái gửi riêng từng kênh (dashboard_ws, webhook, email).
- Gắn cờ chế độ diễn tập (is_demo, source) và xác nhận đã nhận cảnh báo (acknowledgement).
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


SEVERITY_TO_LEGACY_LEVEL = {
    "INFO": "safe",
    "WARNING": "warn",
    "CRITICAL": "danger",
}


class AlertRouter:
    """Quản lý phân loại, chống lặp, trạng thái kênh và xác nhận cảnh báo."""

    def __init__(self, dedupe_window_sec: float = 5.0):
        self.dedupe_window_sec = max(0.0, float(dedupe_window_sec))
        self._last_seen: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def normalize_severity(severity: str) -> str:
        s = str(severity or "INFO").strip().upper()
        if s in ("CRITICAL", "DANGER", "HIGH", "SOS"):
            return "CRITICAL"
        if s in ("WARNING", "WARN", "MEDIUM"):
            return "WARNING"
        return "INFO"

    def route_alert(
        self,
        alerts_store: List[Dict[str, Any]],
        alert_type: str,
        message: str,
        severity: str = "INFO",
        source: str = "system",
        is_demo: bool = True,
        notifier: Any = None,
        extra: Optional[Dict[str, Any]] = None,
        dedupe_window_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Tạo sự kiện cảnh báo chuẩn hóa, áp dụng dedupe và ghi nhận trạng thái kênh."""
        norm_sev = self.normalize_severity(severity)
        window = self.dedupe_window_sec if dedupe_window_sec is None else max(0.0, float(dedupe_window_sec))
        dedupe_key = f"{alert_type}:{source}:{norm_sev}"
        now_mono = time.monotonic()

        # The lock spans dispatch so an in-flight duplicate is held until the
        # first event has populated the cache, then it receives the deduped result.
        with self._lock:
            if window > 0.0 and dedupe_key in self._last_seen:
                last_t, last_ev = self._last_seen[dedupe_key]
                if (now_mono - last_t) < window:
                    return {"deduped": True, "event": last_ev}

            # Keep routing and dedupe atomic, including webhook dispatch, so a
            # concurrent duplicate cannot pass while the first alert is in flight.
            return self._route_alert_locked(
                alerts_store, alert_type, message, norm_sev, source, is_demo,
                notifier, extra, dedupe_key, now_mono,
            )

    def _route_alert_locked(
        self,
        alerts_store: List[Dict[str, Any]],
        alert_type: str,
        message: str,
        norm_sev: str,
        source: str,
        is_demo: bool,
        notifier: Any,
        extra: Optional[Dict[str, Any]],
        dedupe_key: str,
        now_mono: float,
    ) -> Dict[str, Any]:
        # Caller holds self._lock for this method's entire dispatch and update.
        event_id = f"evt_{uuid.uuid4().hex[:10]}"
        now_dt = datetime.now(timezone.utc)
        channels: Dict[str, str] = {
            "dashboard_ws": "sent",
            "webhook": "skipped",
            "email": "skipped",
        }

        if norm_sev == "CRITICAL":
            if notifier is not None and not is_demo:
                try:
                    # Giảm dữ liệu nhạy cảm: chỉ gửi loại sự cố, thời gian, mức độ và tóm tắt ngắn
                    minimal_extra = {
                        "event_id": event_id,
                        "severity": norm_sev,
                        "source": source,
                        "is_demo": is_demo,
                    }
                    if extra and "gps" in extra and extra["gps"]:
                        minimal_extra["gps"] = extra["gps"]
                    res = notifier.send_alert(
                        alert_type=alert_type,
                        message=message,
                        extra=minimal_extra,
                    )
                    channels["webhook"] = "sent" if res.get("delivered") else "failed"
                except Exception:
                    channels["webhook"] = "failed"
            elif is_demo:
                channels["webhook"] = "simulated_demo"
                channels["email"] = "blocked_demo"

        event: Dict[str, Any] = {
            "event_id": event_id,
            "timestamp": now_dt.isoformat(),
            "time": datetime.now().strftime("%H:%M:%S"),
            "alert_type": alert_type,
            "severity": norm_sev,
            "level": SEVERITY_TO_LEGACY_LEVEL[norm_sev],
            "source": source,
            "is_demo": bool(is_demo),
            "message": message,
            "channels": channels,
            "acknowledged": False,
            "acknowledged_by": None,
            "acknowledged_at": None,
        }

        alerts_store.append(event)
        if len(alerts_store) > 50:
            del alerts_store[:-50]
        self._last_seen[dedupe_key] = (now_mono, event)
        return {"deduped": False, "event": event}

    @staticmethod
    def acknowledge_alert(
        alerts_store: List[Dict[str, Any]],
        event_id: str,
        actor: str = "Caregiver",
    ) -> Optional[Dict[str, Any]]:
        """Đánh dấu cảnh báo đã được người giám hộ xác nhận."""
        for item in reversed(alerts_store):
            if item.get("event_id") == event_id:
                item["acknowledged"] = True
                item["acknowledged_by"] = actor
                item["acknowledged_at"] = datetime.now(timezone.utc).isoformat()
                return item
        return None
