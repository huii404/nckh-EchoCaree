# Sơ đồ 2: Luồng Smart SOS Đa tầng & Xác minh 15–30 Giây (Mermaid Sequence)

> Đây là luồng kiến trúc đầy đủ. Với demo 30/11, chỉ trình bày trigger voice/nút hoặc kịch bản đã kiểm thử; các trigger Lifestyle và các hình thức gọi điện/chuyển tiếp chưa được xác nhận là tích hợp thực tế nằm ngoài phạm vi demo. Xem [Sơ đồ phạm vi demo](./06_pham_vi_demo_30_11.md).

```mermaid
sequenceDiagram
    autonumber
    participant App as App / Cảm biến Điện thoại
    participant SOS as Smart SOS Engine (Python)
    participant User as Người khiếm thị
    participant Fam1 as Người thân Ưu tiên 1
    participant Fam2 as Người thân Ưu tiên 2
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
        and Leo thang người thân (Tầng 1)
            SOS->>Fam1: Gửi GPS + Trạng thái sự cố + Hồ sơ y tế số + Gọi khẩn cấp
        end
        opt Người thân 1 không tiếp nhận sau thời gian chờ
            SOS->>Fam2: Leo thang gửi toàn bộ thông tin cấp cứu sang Người thân Ưu tiên 2
        end
    end
```
