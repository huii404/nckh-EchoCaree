# Sơ đồ 5: Kiến trúc Kết nối Thiết bị & Giao diện Dashboard Người giám hộ

```mermaid
flowchart LR
    subgraph PATIENT["1. THIẾT BỊ NGƯỜI KHIẾM THỊ (Webcam Laptop / Camera Điện thoại)"]
        CAM["Camera (HD WebRTC/WebSocket)<br/>Quét vật cản, hộp thuốc & tiền VNĐ"]
        MIC["Micro & Loa / Tai nghe<br/>Lệnh giọng nói, hỏi đáp, TTS phản hồi"]
        ACC["Cảm biến điện thoại (Gia tốc / GPS)<br/>(Nhánh mở rộng — demo dùng phím giả lập)"]
    end

    subgraph SERVER["2. BACKEND PYTHON ML CORE (FastAPI Server)"]
        WS_CAM["WebSocket /ws/camera<br/>Nhận frame ảnh JPEG & trả Telemetry HUD"]
        WS_SEN["WebSocket /ws/sensors<br/>Nhận telemetry cảm biến thời gian thực"]
        WS_CARE["WebSocket /ws/caregiver<br/>Đẩy sự kiện, snapshot & cảnh báo tức thời"]
        BRAIN["Context-Aware Coordinator<br/>Điều phối State Machine 6 pha"]
        PIPE["BlindAssistPipeline<br/>MediaPipe + Depth-V2 + PaddleOCR<br/>+ MobileNet VNĐ + SmartSOS"]
        DB["Demo Event Logger (JSONL) & Auth SQLite<br/>Lưu sự kiện quét thuốc, SOS, camera & tài khoản"]
        LOC_API["REST POST /api/v1/location<br/>Nhận tọa độ GPS tự động từ trình duyệt"]
    end

    subgraph CAREGIVER_UI["3. GIAO DIỆN WEB NGƯỜI GIÁM HỘ (web_caregiver/ — 4 Tab)"]
        UI_OVERVIEW["Màn hình Tổng quan<br/>Ưu tiên cảnh báo cần chú ý, tự động lấy vị trí GPS trình duyệt;<br/>Badge phân biệt rõ Live Device vs Mock Demo"]
        UI_CAM["Tab Camera AI kèm Telemetry HUD<br/>Hiển thị trực quan: State hiện tại, FPS, Latency ms,<br/>Bounding Box vật cản/thuốc/tiền & chế độ quét chủ động liên tục"]
        UI_MED["Quản lý Thuốc & Xác minh An toàn<br/>Lịch sử quét thuốc, gắn cờ NEEDS_VERIFICATION<br/>khi thiếu HSD/ảnh mờ, đối chiếu dị ứng tức thời"]
        UI_SOS["Banner SOS xuyên suốt giao diện<br/>Thời điểm bắt đầu, lý do, đếm ngược xác minh 15–30s,<br/>Nút thao tác 'Leo thang khẩn cấp' & 'Xác nhận an toàn'"]
        UI_LOGS["Nhật ký Sự kiện & Chế độ Demo<br/>Log chi tiết có mốc thời gian; công cụ giả lập sự kiện<br/>được gắn nhãn rõ ràng phục vụ diễn tập"]
    end

    CAM -->|"Frame JPEG qua WebSocket"| WS_CAM
    MIC <-->|"Audio / TTS"| PIPE
    ACC -.->|"JSON cảm biến"| WS_SEN

    WS_CAM --> BRAIN
    WS_SEN --> BRAIN
    BRAIN --> PIPE
    PIPE --> DB

    DB -->|"Snapshot / Live Events"| WS_CARE
    WS_CARE --> UI_OVERVIEW
    UI_OVERVIEW -.->|"Auto Geolocation"| LOC_API
    LOC_API --> DB
    WS_CARE --> UI_CAM
    WS_CARE --> UI_MED
    WS_CARE --> UI_SOS
    WS_CARE --> UI_LOGS
```

## Ghi chú Giao diện Người giám hộ
- **Telemetry HUD:** Cung cấp thông tin kỹ thuật trực quan ngay trên tab Camera (Trạng thái máy trạng thái, tốc độ xử lý FPS, độ trễ mili-giây và danh sách đối tượng nhận diện).
- **Minh bạch hóa dữ liệu:** Nhãn trạng thái kết nối phân định rõ ràng giữa dữ liệu thiết bị thực (`LIVE DEVICE`) và dữ liệu thử nghiệm nội bộ (`DEMO DATA`), tránh gây hiểu lầm khi đánh giá.
