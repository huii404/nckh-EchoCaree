# Sơ đồ 6: Phạm vi demo EchoCaree ngày 30/11/2026

Sơ đồ này lọc từ kiến trúc toàn repository theo các luồng sẽ tập trung trình diễn. Nó **không** có nghĩa các module ngoài phạm vi đã bị xóa khỏi repo.
Chi tiết cơ chế chuyển trạng thái ngữ cảnh và hàng đợi âm thanh ưu tiên xem tại [Sơ đồ 7: Context Brain & Audio Queue](./07_context_brain_state_machine.md).

```mermaid
flowchart LR
    subgraph USER["Người dùng khiếm thị"]
        CAM["Camera / ảnh tải lên"]
        VOICE["Loa/TTS và cảnh báo tại chỗ"]
        SOSIN["Kịch bản SOS có kiểm soát<br/>giọng nói hoặc nút demo"]
    end

    subgraph INPUT["Cấu hình và dữ liệu demo"]
        MAPX["Mẫu Excel map nhà<br/>phòng, chiều rộng/dài, mốc X/Y"]
        MAPJSON["JSON map đã kiểm tra<br/>dùng trực tiếp trong demo"]
        MED["Ảnh hộp/vỉ thuốc<br/>và text OCR"]
        MONEY["Ảnh tiền polymer VNĐ"]
    end

    subgraph CORE["Python API và các core tích hợp"]
        API["FastAPI / REST và WebSocket"]
        OBST["Vật cản + khoảng cách<br/>MediaPipe/Depth + map nhà"]
        OCR["OCR tiếng Việt<br/>thuốc và chữ số tiền"]
        MEDCHECK["Đối chiếu thuốc<br/>đọc được / cần xác minh"]
        VND["Phân loại mệnh giá<br/>đối chiếu CNN và OCR"]
        SOS["SOS demo giới hạn<br/>xác minh và trạng thái leo thang"]
        ROUTER["Chính sách cảnh báo<br/>mức độ + chống gửi lặp"]
        EMAIL["Email caregiver tùy cấu hình<br/>chỉ sự kiện nghiêm trọng"]
    end

    subgraph CARE["Dashboard người giám hộ"]
        OVER["Tổng quan<br/>cảnh báo trước, trạng thái kết nối"]
        CAMTAB["Camera AI<br/>vật cản / thuốc / tiền"]
        MEDTAB["Lịch sử quét thuốc<br/>kết quả và mục cần xác minh"]
        SOSB["Banner SOS<br/>lý do, thời gian, trạng thái"]
        LOGS["Nhật ký & Demo<br/>dữ liệu mô phỏng được gắn nhãn"]
    end

    CAM --> API
    MAPX -. "chuyển/chuẩn bị trước demo" .-> MAPJSON
    MAPJSON --> OBST
    API --> OBST
    API --> OCR
    MED --> OCR
    MONEY --> OCR
    OCR --> MEDCHECK
    OCR --> VND
    OBST --> VOICE
    MEDCHECK --> VOICE
    VND --> VOICE
    SOSIN --> SOS
    SOS --> VOICE
    OBST --> ROUTER
    MEDCHECK --> ROUTER
    VND --> ROUTER
    SOS --> ROUTER
    ROUTER --> EMAIL
    OBST --> CAMTAB
    MEDCHECK --> MEDTAB
    VND --> CAMTAB
    SOS --> SOSB
    API --> OVER
    API --> LOGS
    API --> CAMTAB

    subgraph PARKED["Ngoài phạm vi demo 30/11 — giữ code cho giai đoạn sau"]
        LIFE["Theo dõi lifestyle<br/>bước/km, giờ ngủ/thức, bất động"]
        PYOD["PyOD phát hiện bất thường"]
        SENSOR["Phone sensor page và luồng cảm biến<br/>trừ khi cần diễn tập trigger SOS đã chạy ổn"]
        EXT["External Vision API fallback<br/>không phải đường xử lý chính"]
    end

```

## Ghi chú phạm vi

- OCR là thành phần dùng chung trong luồng thuốc và tiền, không phải một phân hệ trình diễn tách rời.
- Mẫu Excel giúp người mới nhập map, nhưng code hiện tại đọc JSON. Chỉ dùng bộ chuyển Excel→JSON nếu hoàn thiện và chốt trước 28/11; nếu không, dùng JSON đã chuẩn bị sẵn.
- Voice/TTS cảnh báo người dùng và trạng thái caregiver trên dashboard được giữ. Gửi webhook ra ngoài chỉ hoạt động nếu endpoint có cấu hình và kết nối.
- Email là logic phụ đề xuất, chưa có trong code hiện tại. Chỉ đưa vào demo nếu SMTP/provider và inbox test sẵn sàng trước ngày đóng băng; chặn email thật trong chế độ giả lập hoặc chỉ gửi tới inbox test.
- Lifestyle/PyOD và cảm biến điện thoại không nằm trong checklist bắt buộc demo. Không xóa module khỏi repository trong đợt chốt demo.
- Hai ngày 28–29/11 dành riêng cho kiểm thử; không train, thêm tính năng hay sửa code.
