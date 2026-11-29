# Sơ đồ 2: Luồng Smart SOS Đa tầng & Xác minh 15–30 Giây (Mermaid Sequence)

> Đây là sơ đồ kiến trúc tham khảo. Dùng code `server.py`, `smart_sos.py`, `alert_router.py` và `notifier.py` làm nguồn sự thật; không xem mọi nhánh minh họa là đã tích hợp.

```mermaid
sequenceDiagram
    autonumber
    participant App as App / Cảm biến Điện thoại
    participant SOS as Smart SOS Engine (Python)
    participant User as Người khiếm thị
    participant Fam1 as Liên hệ khẩn cấp có email
    participant Around as Người xung quanh

    App->>SOS: Kích hoạt: Té ngã (gia tốc điện thoại) / Từ khóa SOS / Quá giờ thức dậy bất thường
    SOS->>User: Hỏi bằng giọng nói: "Bạn có ổn không? Nói 'Tôi ổn' để hủy"
    Note over SOS,User: Đếm ngược xác minh 15–30 giây (Lọc báo động giả)

    alt Người dùng phản hồi "Tôi ổn"
        User-->>SOS: Xác nhận an toàn
        SOS-->>User: Hủy cảnh báo SOS & ghi nhật ký sinh hoạt
    else Hết 15–30 giây không phản hồi
        par Cảnh báo tại chỗ
            SOS->>Around: Phát còi báo động lớn + Đọc to Hồ sơ y tế số (Nhóm máu, bệnh nền, dị ứng)
        and Gửi thông báo nếu đã cấu hình
            SOS->>Fam1: SMTP: sự cố + GPS + tóm tắt y tế
        end
    end
```

Backend tự kiểm tra hết hạn xác minh ngay cả khi Dashboard không mở. Email chỉ gửi khi `SOS_EMAIL_ENABLED=true`, `ECHOCAREE_ENV=local`, cấu hình SMTP hợp lệ và hồ sơ có liên hệ email; webhook là kênh riêng nếu URL nhận POST được cấu hình. Chưa có gọi điện hay leo thang nhiều tầng tự động.
