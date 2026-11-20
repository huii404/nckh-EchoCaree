# Sơ đồ 1: Kiến trúc Tổng thể Hệ thống (Mermaid)

```mermaid
flowchart LR
    subgraph INPUT["1. ĐẦU VÀO & CẢM BIẾN"]
        V["Giọng nói & Âm thanh nền<br/>(Lệnh, từ khóa SOS, khàn tiếng, ho)"]
        C["Camera & Sơ đồ nhà<br/>(Hộp/đơn thuốc, đồ vật, Map)"]
        SW["Đồng hồ thông minh (BLE)<br/>(Nhịp tim, Huyết áp, Té ngã)"]
        MP["Hồ sơ y tế số<br/>(Nhóm máu, bệnh nền, dị ứng)"]
    end

    subgraph CORE["2. PYTHON ML CORE (AI LOCAL - PERMISSIVE LICENSE)"]
        STT["SYSTRAN/faster-whisper (MIT)<br/>STT & Từ khóa khẩn cấp"]
        OCR["PaddlePaddle/PaddleOCR (Apache-2.0)<br/>Đọc hộp & đơn thuốc"]
        VIS["MediaPipe + Depth-Anything-V2 (Apache-2.0)<br/>Nhận diện đồ vật & Đo khoảng cách (mét)"]
        AUD["Librosa + SpeechBrain (ISC / Apache-2.0)<br/>Phân tích tiếng ho & sắc thái giọng"]
        BLE["hbldh/bleak (MIT)<br/>Đọc GATT nhịp tim / huyết áp"]
        SOS["Smart SOS Engine<br/>Xác minh 15-30s & Lọc báo giả"]
    end

    subgraph CLOUD["3. WEB / APP BACKEND & EXTERNAL API"]
        API["External AI API<br/>(Giảm tải NLP & ngữ cảnh phức tạp)"]
        DB["Nhật ký Y tế & Bản đồ<br/>(Uống thuốc 2 chiều, lịch sử sinh tồn)"]
    end

    subgraph OUTPUT["4. ĐẦU RA & CẢNH BÁO"]
        TTS["Phản hồi tại chỗ (TTS + Còi)<br/>Chỉ dẫn mét, đọc thuốc, đọc hồ sơ cấp cứu"]
        CARE["Smart SOS Đa tầng<br/>Gửi GPS + Sinh tồn + Hồ sơ y tế<br/>theo thứ tự ưu tiên tới người thân"]
    end

    V --> STT
    V --> AUD
    C --> OCR
    C --> VIS
    SW --> BLE
    MP --> SOS

    STT --> SOS
    AUD --> SOS
    BLE --> SOS
    VIS --> TTS
    OCR --> TTS
    OCR --> DB
    BLE --> DB

    CORE <--> API
    SOS -->|"Cảnh báo sớm / Còi tại chỗ"| TTS
    SOS -->|"Không phản hồi sau 15-30s"| CARE
    DB --> CARE
```
