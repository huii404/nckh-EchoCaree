"""
Gửi cảnh báo khẩn cấp (Smart SOS, bất thường lối sống, nhắc uống thuốc) về Web/App người giám hộ.
Hỗ trợ nạp cấu hình từ `.env`, gửi HTTP POST thực tế với retry giới hạn, và che giấu tuyệt đối push token.
"""

import copy
import os
import re
import smtplib
import ssl
import threading
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

import requests

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


class CaregiverNotifier:
    _PLACEHOLDER_TOKENS = {"", "your_caregiver_push_token_here"}

    def __init__(
        self,
        endpoint: Optional[str] = None,
        push_token: Optional[str] = None,
        timeout_sec: float = 1.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.1,
        load_env: bool = True,
        quiet: bool = False,
    ):
        if load_env and load_dotenv is not None:
            load_dotenv(override=False)

        raw_endpoint = endpoint if endpoint is not None else os.getenv("CAREGIVER_WEBHOOK_URL", "")
        self.endpoint: str = str(raw_endpoint).strip()

        raw_token = push_token if push_token is not None else os.getenv("CAREGIVER_PUSH_TOKEN", "")
        token_clean = str(raw_token).strip()
        self._push_token: Optional[str] = None if token_clean in self._PLACEHOLDER_TOKENS else token_clean

        self.timeout_sec: float = max(0.05, float(timeout_sec))
        self.max_retries: int = max(0, int(max_retries))
        self.retry_backoff_sec: float = max(0.0, float(retry_backoff_sec))
        self.quiet: bool = bool(quiet)

        self._lock = threading.Lock()
        self.sent_alerts: List[Dict[str, Any]] = []

    def __repr__(self) -> str:
        with self._lock:
            count = len(self.sent_alerts)
        return (
            f"CaregiverNotifier(endpoint={self.endpoint!r}, "
            f"has_push_token={bool(self._push_token)}, sent_count={count})"
        )

    def _sanitize_error(self, text: str) -> str:
        sanitized = "" if text is None else str(text)
        if self._push_token:
            sanitized = sanitized.replace(self._push_token, "[REDACTED]")
        sanitized = re.sub(r"(?i)(Bearer\s+)\S+", r"\1[REDACTED]", sanitized)
        return sanitized

    def _sanitize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if not self._push_token:
            return record
        token = self._push_token

        def _walk(item: Any) -> Any:
            if isinstance(item, str):
                return item.replace(token, "[REDACTED]")
            if isinstance(item, dict):
                return {k: _walk(v) for k, v in item.items()}
            if isinstance(item, list):
                return [_walk(v) for v in item]
            return item

        return _walk(record)

    def send_alert(
        self,
        alert_type: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        wire_payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "alert_type": alert_type,
            "message": message,
            "extra": copy.deepcopy(extra) if extra is not None else {},
        }

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self._push_token:
            headers["Authorization"] = f"Bearer {self._push_token}"

        delivered = False
        status_code: Optional[int] = None
        error: Optional[str] = None
        attempts = 0

        if re.fullmatch(r"https?://(?:127\.0\.0\.1|localhost):\d+/api/v1/caregiver/alerts/?", self.endpoint, re.IGNORECASE):
            error = "Webhook trỏ vào route nội bộ không nhận POST; hãy cấu hình dịch vụ webhook thật."
        elif not self.endpoint.lower().startswith(("http://", "https://")):
            error = "Endpoint webhook không hợp lệ hoặc chưa được cấu hình."
        else:
            total_attempts = self.max_retries + 1
            for attempt in range(1, total_attempts + 1):
                attempts = attempt
                try:
                    resp = requests.post(
                        self.endpoint,
                        json=wire_payload,
                        headers=headers,
                        timeout=self.timeout_sec,
                    )
                    status_code = int(resp.status_code)
                    if 200 <= status_code < 300:
                        delivered = True
                        error = None
                        break
                    error = f"HTTP {status_code}"
                    if status_code == 429 or status_code >= 500:
                        if attempt < total_attempts and self.retry_backoff_sec > 0:
                            time.sleep(self.retry_backoff_sec * attempt)
                        continue
                    break
                except (requests.Timeout, requests.ConnectionError, requests.RequestException) as exc:
                    status_code = None
                    error = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                    if attempt < total_attempts and self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * attempt)
                except Exception as exc:
                    status_code = None
                    error = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                    break

        record: Dict[str, Any] = {
            "timestamp": wire_payload["timestamp"],
            "alert_type": wire_payload["alert_type"],
            "message": wire_payload["message"],
            "extra": copy.deepcopy(wire_payload["extra"]),
            "endpoint": self.endpoint,
            "delivered": delivered,
            "status_code": status_code,
            "error": error,
            "attempts": attempts,
        }
        record = self._sanitize_record(record)

        with self._lock:
            self.sent_alerts.append(copy.deepcopy(record))

        if not self.quiet:
            print(
                f"[ALERT -> Caregiver] type={alert_type} delivered={delivered} "
                f"status={status_code} attempts={attempts}"
            )

        return record

    def send_sos_escalation(
        self,
        trigger_reason: str,
        gps: Dict[str, float],
        medical_summary: str,
        contacts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Gửi gói tin SOS kèm GPS & Hồ sơ y tế số theo thứ tự ưu tiên người thân."""
        if self.endpoint:
            result = self.send_alert(
                alert_type="SMART_SOS_ESCALATED",
                message=f"Kích hoạt SOS ({trigger_reason}). {medical_summary}",
                extra={"gps": gps, "priority_contacts": contacts},
            )
            webhook_status = "sent" if result["delivered"] else "failed"
        else:
            result = {"delivered": False, "status_code": None, "error": None, "attempts": 0}
            webhook_status = "skipped_unconfigured"
        email_status = self._send_sos_email(trigger_reason, gps, medical_summary, contacts)
        result["channels"] = {"webhook": webhook_status, "email": email_status}
        result["delivered"] = webhook_status == "sent" or email_status == "sent"
        return result

    def _send_sos_email(
        self, trigger_reason: str, gps: Dict[str, float], medical_summary: str,
        contacts: List[Dict[str, Any]],
    ) -> str:
        if os.getenv("SOS_EMAIL_ENABLED", "false").lower() != "true":
            return "skipped_disabled"
        if os.getenv("ECHOCAREE_ENV", "demo").lower() == "demo":
            return "blocked_demo"
        host = os.getenv("SMTP_HOST", "").strip()
        user = os.getenv("SMTP_USER", "").strip()
        password = os.getenv("SMTP_PASSWORD", "")
        if host.lower() == "smtp.gmail.com":
            password = password.replace(" ", "")
        sender = os.getenv("SMTP_FROM", "").strip()
        recipients = sorted({str(c.get("email", "")).strip() for c in contacts
                             if isinstance(c, dict) and re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", str(c.get("email", "")).strip())})
        if not (host and sender and recipients):
            return "skipped_unconfigured"
        try:
            port = int(os.getenv("SMTP_PORT", "587"))
            if not 1 <= port <= 65535:
                return "failed"
            message = EmailMessage()
            message["Subject"] = "EchoCaree: cảnh báo SOS"
            message["From"] = sender
            message["To"] = ", ".join(recipients)
            message.set_content(
                f"Phát hiện: {trigger_reason}\n{medical_summary}\n"
                f"Vị trí gần nhất: {gps.get('lat')}, {gps.get('lng')}\n"
            )
            use_ssl = os.getenv("SMTP_USE_SSL", "false").lower() == "true"
            context = ssl.create_default_context()
            if use_ssl:
                with smtplib.SMTP_SSL(host, port, timeout=10, context=context) as client:
                    if user:
                        client.login(user, password)
                    client.send_message(message)
            else:
                with smtplib.SMTP(host, port, timeout=10) as client:
                    client.starttls(context=context)
                    if user:
                        client.login(user, password)
                    client.send_message(message)
            return "sent"
        except (OSError, smtplib.SMTPException, ValueError):
            return "failed"
