# Sơ đồ 1: Kiến trúc Tổng thể Hệ thống (Web – App – Python ML – Context Brain)

> Sơ đồ này là kiến trúc mục tiêu lịch sử; các nhánh và tên module chưa chắc còn trong runtime. Đối chiếu `server.py`, `unified_vision_engine.py` và README trước khi dùng như sơ đồ code hiện tại.
> Phạm vi demo và phần mở rộng cần đối chiếu README hiện hành; tài liệu phạm vi trước đây không có trong checkout.
> Nhật ký cũ ghi một số kết quả kiểm thử 27/11/2026, nhưng báo cáo được dẫn không tồn tại trong checkout hiện tại; chưa thể tái kiểm chứng từ artefact.

```mermaid
flowchart TB
    subgraph INPUT["1. ĐẦU VÀO PHẦN MỀM & DỮ LIỆU CẤU HÌNH"]
        V["Giọng nói người dùng<br/>(Lệnh hỏi thuốc, đếm tiền, từ khóa SOS)"]
        C["Camera điện thoại / Webcam HD<br/>(Frame ảnh vật cản, hộp/vỉ thuốc, tờ tiền)"]
        MAP_CFG["Bản đồ nhà đo thực (ECHOCARE_INDOOR_MAP)<br/>Không nạp bản đồ mẫu vào luồng live"]
        MP["Hồ sơ y tế (SQLite của tài khoản)<br/>Mặc định để trống tới khi người dùng nhập"]
        LS["Cảm biến điện thoại (Gia tốc / GPS)<br/>(Nhánh mở rộng — hoãn khỏi demo 30/11)"]
    end

    subgraph BRAIN_LAYER["2. BỘ NÃO ĐIỀU PHỐI NGỮ CẢNH (Context-Aware Coordinator)"]
        GATE["Fast Scene Gatekeeper<br/>Phân loại đặc trưng ảnh & ý định giọng nói"]
        SM["Điều phối xử lý theo nhánh<br/>(không phải state machine 6 pha đã xác nhận)"]
    end

    subgraph CORE["3. PYTHON ML & BACKEND CORE (PERMISSIVE LICENSE)"]
        API_GW["FastAPI<br/>REST & WebSocket API; xem route hiện hành trong server.py"]
        VIS["map_vision (Apache-2.0)<br/>MediaPipe + Depth-Anything-V2 + Landmark Localizer"]
        OCR_MOD["medicine_ocr<br/>OCR + bộ phân loại ảnh thuốc + kiểm tra theo luật"]
        VND_MOD["UnifiedVisionEngine<br/>Detector tiền + OCR/logic theo code"]
        STT_MOD["voice_io (MIT)<br/>faster-whisper / PhoWhisper CT2 (int8 CPU)"]
        SOS_MOD["sos_engine<br/>Smart SOS: Đếm ngược 15–30s & Cảnh báo đa tầng"]
        EXT_API["External Vision API Fallback (Gemini Flash)<br/>(Kênh dự phòng khi độ tin cậy local thấp)"]
        LIFE_MOD["lifestyle_tracker (BSD-2-Clause)<br/>PyOD IForest/LOF (Nhánh mở rộng)"]
    end

    subgraph OUTPUT["4. ĐẦU RA, PHẢN HỒI & GIÁM SÁT HAI CHIỀU"]
        TTS_Q["Audio phản hồi trên client<br/>TTS / âm báo / rung theo từng luồng; chưa có hàng đợi ưu tiên chung được xác nhận"]
        CARE_DASH["Caregiver Web Dashboard (web_caregiver/)<br/>Telemetry HUD realtime (State, FPS, Latency),<br/>Banner SOS leo thang, Tab Thuốc/Tiền/Camera, phân biệt Live vs Demo"]
    end

    %% Luồng dữ liệu vào
    C --> GATE
    V --> STT_MOD
    STT_MOD --> GATE
    MAP_CFG --> VIS
    MP --> OCR_MOD
    MP --> SOS_MOD
    LS -.-> LIFE_MOD

    %% Điều phối hiện hành theo API/worker, sơ đồ không tuyên bố máy trạng thái 6 pha
    GATE --> SM
    SM --> VIS
    SM --> OCR_MOD
    SM --> VND_MOD
    SM --> SOS_MOD

    %% Xử lý Core & Fallback
    OCR_MOD -.->|"Độ tin cậy thấp / cần xác thực"| EXT_API
    VIS --> API_GW
    OCR_MOD --> API_GW
    VND_MOD --> API_GW
    SOS_MOD --> API_GW
    LIFE_MOD -.-> API_GW

    %% Đầu ra
    VIS -->|"Cảnh báo vật cản"| TTS_Q
    OCR_MOD -->|"Tên thuốc / HSD / Cảnh báo dị ứng"| TTS_Q
    VND_MOD -->|"Mệnh giá / Tổng tiền"| TTS_Q
    SOS_MOD -->|"Hỏi xác minh / Còi SOS"| TTS_Q

    API_GW --> CARE_DASH
    SOS_MOD -->|"Leo thang khẩn cấp"| CARE_DASH
```

## Ghi chú Kiến trúc
- **Điều phối:** `UnifiedVisionEngine` và các handler API/worker hiện có thực hiện các nhánh nhận diện. Sơ đồ này không tuyên bố có state machine 6 pha.
- **Cơ chế an toàn:** Cần đánh giá từng luồng âm thanh/TTS trong code và trên thiết bị; sơ đồ này không khẳng định có priority queue hoặc preemption toàn cục.
- **Phân định phạm vi:** Kiểm tra runtime và README để biết nhánh nào đang hoạt động; không suy ra trạng thái chỉ từ sơ đồ kiến trúc lịch sử.
