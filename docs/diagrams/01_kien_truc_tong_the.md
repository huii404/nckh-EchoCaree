# Sơ đồ 1: Kiến trúc Tổng thể Hệ thống (Web – App – Lifestyle – Python ML)

```mermaid
flowchart LR
    subgraph INPUT["1. ĐẦU VÀO PHẦN MỀM & THIẾT BỊ SẴN CÓ"]
        V["Giọng nói người dùng<br/>(Lệnh tìm đồ, chỉ đường, từ khóa SOS)"]
        C["Camera & Sơ đồ nhà<br/>(Hộp/đơn thuốc, đồ vật, Map)"]
        LS["Dữ liệu Lối sống (App / Điện thoại)<br/>(Số km/bước đi mỗi ngày, khung giờ<br/>thức dậy/ngủ, cảm biến té ngã điện thoại)"]
        MP["Hồ sơ y tế số & Cấu hình<br/>(Nhóm máu, bệnh nền, dị ứng,<br/>thói quen sinh hoạt chuẩn)"]
    end

    subgraph CORE["2. PYTHON ML & BACKEND CORE (PERMISSIVE LICENSE)"]
        API_GW["fastapi/fastapi (MIT)<br/>Web/App REST & WebSocket API"]
        STT["SYSTRAN/faster-whisper & VinAI/PhoWhisper<br/>Nhận diện giọng nói & từ khóa SOS"]
        OCR["PaddlePaddle/PaddleOCR & VietOCR<br/>Đọc hộp & đơn thuốc tiếng Việt"]
        VIS["YOLOv8-OIV7 / MediaPipe + Depth-Anything-V2<br/>Nhận diện đồ vật, Đo mét & Cảnh báo Rung"]
        VND["VNĐ Currency Classifier (MobileNet)<br/>Nhận diện mệnh giá Tiền Việt Nam"]
        LIFE["yzhao062/pyod (BSD-2-Clause)<br/>Theo dõi lối sống & phát hiện bất thường<br/>(quá giờ dậy, ít vận động, bất động lâu)"]
        SOS["Smart SOS Engine<br/>Xác minh 15-30s & Lọc báo động giả"]
    end

    subgraph CLOUD["3. WEB / APP QUẢN LÝ NGƯỜI THÂN"]
        EXT["External AI API<br/>(Giảm tải NLP & tổng hợp báo cáo)"]
        DB["Cơ sở dữ liệu Nhật ký<br/>(Lịch uống thuốc 2 chiều,<br/>biểu đồ km/ngày & giờ ngủ/thức)"]
    end

    subgraph OUTPUT["4. ĐẦU RA & CẢNH BÁO"]
        TTS["Phản hồi tại chỗ (Giọng nói + Còi)<br/>Chỉ dẫn mét, đọc thuốc, nhắc uống thuốc,<br/>nhắc vận động & đọc hồ sơ cấp cứu"]
        CARE["Smart SOS Đa tầng & Báo cáo<br/>Gửi GPS + Hồ sơ y tế số theo thứ tự ưu tiên<br/>và nhật ký lối sống cho người thân"]
    end

    V --> STT
    C --> OCR
    C --> VIS
    C --> VND
    LS --> LIFE
    MP --> SOS
    MP --> LIFE

    STT --> API_GW
    OCR --> API_GW
    VIS --> API_GW
    LIFE --> API_GW

    STT --> SOS
    LIFE -->|"Bất thường sinh hoạt / Té ngã"| SOS
    VIS --> TTS
    VND --> TTS
    OCR --> TTS
    OCR --> DB
    LIFE --> DB

    API_GW <--> EXT
    API_GW <--> DB
    SOS -->|"Hỏi thăm / Còi tại chỗ"| TTS
    SOS -->|"Không phản hồi sau 15-30s"| CARE
    DB --> CARE
```
