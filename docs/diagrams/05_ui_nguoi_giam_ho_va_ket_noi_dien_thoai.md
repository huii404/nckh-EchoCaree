# Sơ đồ 5: Kiến trúc Kết nối Điện thoại (Demo/Thực tế) & Giao diện UI Người giám hộ

Sơ đồ này bổ sung giải pháp cho câu hỏi về **UI Người giám hộ** và **tận dụng Camera nét + Cảm biến điện thoại qua WebSocket** khi chạy demo AI trên Laptop (`note.txt` Câu 1, Câu 4 & Câu 8).

```mermaid
flowchart LR
    subgraph PATIENT["1. THIẾT BỊ NGƯỜI KHIẾM THỊ (Điện thoại / hoặc Arduino sau này)"]
        CAM["Camera điện thoại (HD)<br/>Quét vật cản & hộp thuốc"]
        ACC["Cảm biến Gia tốc / Con quay / GPS<br/>Đếm bước, đo km, phát hiện té ngã"]
        MIC["Micro & Loa<br/>Lệnh giọng nói, hỏi xác minh 15-30s, còi SOS"]
    end

    subgraph SERVER["2. BACKEND PYTHON ML (Laptop Demo / Cloud Server)"]
        WS_CAM["WebSocket /ws/camera<br/>(hoặc WebRTC)"]
        WS_SEN["WebSocket /ws/sensors"]
        REST["FastAPI REST API<br/>/api/v1/medicine, /lifestyle, /sos"]
        PIPE["BlindAssistPipeline<br/>MediaPipe + Depth-V2 + PaddleOCR<br/>+ PyOD + faster-whisper + SmartSOS"]
        DB["Cơ sở dữ liệu Nhật ký<br/>(Lối sống, Thuốc, SOS, GPS)"]
    end

    subgraph CAREGIVER_UI["3. GIAO DIỆN WEB / APP NGƯỜI GIÁM HỘ (Caregiver Dashboard)"]
        UI_OVERVIEW["Màn hình Tổng quan<br/>Trạng thái hiện tại: An toàn / Cần hỏi thăm / SOS"]
        UI_LIFE["Biểu đồ Lối sống<br/>Số km/bước 7 ngày, giờ thức/ngủ, thời gian bất động"]
        UI_MED["Quản lý Thuốc 2 chiều<br/>Lịch uống thuốc, log đã uống/bỏ liều, cảnh báo dị ứng"]
        UI_CAM["Tab Camera AI<br/>Kiểm thử nhận diện Thuốc, Vật cản & Tiền VNĐ"]
        UI_SOS["Bản đồ GPS & Hồ sơ Y tế số<br/>Vị trí khẩn cấp, nhóm máu, bệnh nền, gọi ưu tiên"]
    end

    CAM -->|"Frame JPEG/WebRTC"| WS_CAM
    ACC -->|"JSON ax,ay,az,lat,lng"| WS_SEN
    MIC <-->|"Audio / TTS"| REST

    WS_CAM --> PIPE
    WS_SEN --> PIPE
    REST <--> PIPE
    PIPE <--> DB

    DB -->|"GET /api/v1/caregiver/dashboard"| UI_OVERVIEW
    DB --> UI_LIFE
    DB --> UI_MED
    PIPE -->|"Push Alert / Smart SOS"| UI_SOS
```
