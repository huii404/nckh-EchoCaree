from __future__ import annotations

from email.message import EmailMessage
import smtplib
import ssl
from typing import Any

from app.config import Settings


def send_acceleration_email(settings: Settings, recipient: str, account_name: str,
                           magnitude: float, threshold: float,
                           location: dict[str, Any] | None, simulated: bool) -> None:
    sender = settings.smtp_sender or settings.smtp_username
    if not all((settings.smtp_host, settings.smtp_username, settings.smtp_password, sender, recipient)):
        raise RuntimeError("SMTP is not configured or the guardian email is missing")

    subject_prefix = "[Kiểm tra] " if simulated else ""
    message = EmailMessage()
    message["Subject"] = f"{subject_prefix}EchoCare | Cảnh báo gia tốc"
    message["From"] = sender
    message["To"] = recipient
    details = [
        f"Xin chào {account_name or 'người giám hộ'},",
        "",
        ("Đây là email kiểm tra kết nối gửi cảnh báo; không có sự kiện gia tốc thực tế." if simulated
         else "Thiết bị EchoCare ghi nhận gia tốc tăng đột ngột."),
        f"Mức ghi nhận: {magnitude:.1f} m/s² (ngưỡng: {threshold:.1f} m/s²).",
        "Đây là tín hiệu cảm biến để gia đình kiểm tra; không phải kết luận đã xảy ra tai nạn.",
    ]
    if location and location.get("latitude") is not None and location.get("longitude") is not None:
        latitude = float(location["latitude"])
        longitude = float(location["longitude"])
        details.extend([
            "",
            f"Vị trí gần nhất: {latitude:.6f}, {longitude:.6f}",
            f"Bản đồ: https://www.openstreetmap.org/?mlat={latitude:.6f}&mlon={longitude:.6f}#map=17/{latitude:.6f}/{longitude:.6f}",
        ])
    else:
        details.extend(["", "Chưa có vị trí GPS gần nhất từ trình duyệt."])
    details.extend(["", "EchoCare"])
    message.set_content("\n".join(details))

    _send_email(settings, message)


def send_voice_emergency_email(settings: Settings, recipient: str, guardian_name: str,
                               transcript: str) -> None:
    sender = settings.smtp_sender or settings.smtp_username
    if not all((settings.smtp_host, settings.smtp_username, settings.smtp_password, sender, recipient)):
        raise RuntimeError("SMTP is not configured or the guardian email is missing")
    message = EmailMessage()
    message["Subject"] = "EchoCare | Yêu cầu hỗ trợ khẩn cấp qua giọng nói"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        f"Xin chào {guardian_name or 'người giám hộ'},\n\n"
        "EchoCare nhận được một yêu cầu hỗ trợ qua mic Camera AI.\n"
        f"Câu hệ thống nhận được: {transcript}\n"
        "Xin hãy liên hệ với người được chăm sóc để kiểm tra ngay.\n"
    )
    _send_email(settings, message)


def _send_email(settings: Settings, message: EmailMessage) -> None:
    context = ssl.create_default_context()
    if settings.smtp_port == 465:
        with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=15, context=context) as server:
            server.login(settings.smtp_username, settings.smtp_password)
            server.send_message(message)
    else:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(settings.smtp_username, settings.smtp_password)
            server.send_message(message)
