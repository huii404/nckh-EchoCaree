# Sơ đồ 2: Luồng Smart SOS Đa tầng & Xác minh 15–30 Giây (Mermaid Sequence)

```mermaid
sequenceDiagram
    autonumber
    participant SW as Đồng hồ / Micro
    participant SOS as Smart SOS Engine (Python)
    participant User as Người khiếm thị
    participant Fam1 as Người thân Ưu tiên 1
    participant Fam2 as Người thân Ưu tiên 2
    participant Around as Người xung quanh

    SW->>SOS: Phát hiện té ngã / Nhịp tim-Huyết áp nguy hiểm / Từ khóa SOS
    SOS->>User: Hỏi bằng giọng nói: "Bạn có ổn không? Nói 'Tôi ổn' để hủy"
    Note over SOS,User: Đếm ngược xác minh 15–30 giây (Lọc báo động giả)

    alt Người dùng phản hồi "Tôi ổn"
        User-->>SOS: Xác nhận an toàn
        SOS-->>User: Hủy cảnh báo SOS & ghi log sự kiện
    else Hết 15–30 giây không phản hồi
        par Cảnh báo tại chỗ
            SOS->>Around: Phát còi báo động lớn + Đọc to Hồ sơ y tế số (Nhóm máu, bệnh nền, dị ứng)
        and Leo thang người thân (Tầng 1)
            SOS->>Fam1: Gửi GPS + Nhịp tim/Huyết áp + Hồ sơ y tế số + Gọi khẩn cấp
        end
        opt Người thân 1 không tiếp nhận sau thời gian chờ
            SOS->>Fam2: Leo thang gửi toàn bộ thông tin cấp cứu sang Người thân Ưu tiên 2
        end
    end
```
