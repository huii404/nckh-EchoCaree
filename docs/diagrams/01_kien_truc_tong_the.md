# Sơ đồ 1: Kiến trúc Tổng thể Hệ thống (Web – App – Python ML – Context Brain)

> Đây là sơ đồ kiến trúc toàn repository bao gồm cả các hướng nghiên cứu mở rộng. 
> Phạm vi trình diễn ngày 30/11/2026 được lọc riêng tại [Sơ đồ 6](./06_pham_vi_demo_30_11.md); các nhánh Lifestyle/PyOD trong sơ đồ này được xếp vào diện phân hệ mở rộng (hoãn khỏi checklist demo).
> Trạng thái kiểm thử mã nguồn 27/11/2026: 35/35 quality/vision/lifestyle/frontend; server/geo độc lập 10 pass, 1 native DLL check skip. HTTP app/worker còn vài ca chưa xác minh do sandbox treo. Xem [báo cáo](../../tests/bao_cao_ra_soat.md).

```mermaid
flowchart TB
    subgraph INPUT["1. ĐẦU VÀO PHẦN MỀM & DỮ LIỆU CẤU HÌNH"]
        V["Giọng nói người dùng<br/>(Lệnh hỏi thuốc, đếm tiền, từ khóa SOS)"]
        C["Camera điện thoại / Webcam HD<br/>(Frame ảnh vật cản, hộp/vỉ thuốc, tờ tiền)"]
        MAP_CFG["Sơ đồ nhà (configs/indoor_map_sample.json)<br/>Kích thước phòng, mốc cố định: cửa, bàn, ghế"]
        MP["Hồ sơ y tế số (configs/medical_profile_sample.json)<br/>Nhóm máu, dị ứng, bệnh nền, lịch uống thuốc"]
        LS["Cảm biến điện thoại (Gia tốc / GPS)<br/>(Nhánh mở rộng — hoãn khỏi demo 30/11)"]
    end

    subgraph BRAIN_LAYER["2. BỘ NÃO ĐIỀU PHỐI NGỮ CẢNH (Context-Aware Coordinator)"]
        GATE["Fast Scene Gatekeeper<br/>Phân loại đặc trưng ảnh & ý định giọng nói"]
        SM["Máy Trạng Thái 6 Pha (State Machine)<br/>IDLE | GUIDANCE | MEDICINE | MONEY | DANGER | EMERGENCY_SOS"]
    end

    subgraph CORE["3. PYTHON ML & BACKEND CORE (PERMISSIVE LICENSE)"]
        API_GW["fastapi/fastapi (MIT)<br/>REST & WebSocket API (/ws/camera, /ws/sensors, /ws/caregiver)"]
        VIS["map_vision (Apache-2.0)<br/>MediaPipe + Depth-Anything-V2 + Landmark Localizer"]
        OCR_MOD["medicine_ocr (Apache-2.0)<br/>PaddleOCR + VietOCR + MobileLiteDW (Lớp 2)"]
        VND_MOD["vnd_currency<br/>MobileNetV3 + OCR kiểm chứng mệnh giá VNĐ"]
        STT_MOD["voice_io (MIT)<br/>faster-whisper / PhoWhisper CT2 (int8 CPU)"]
        SOS_MOD["sos_engine<br/>Smart SOS: Đếm ngược 15–30s & Cảnh báo đa tầng"]
        EXT_API["External Vision API Fallback (Gemini Flash)<br/>(Kênh dự phòng khi độ tin cậy local thấp)"]
        LIFE_MOD["lifestyle_tracker (BSD-2-Clause)<br/>PyOD IForest/LOF (Nhánh mở rộng)"]
    end

    subgraph OUTPUT["4. ĐẦU RA, PHẢN HỒI & GIÁM SÁT HAI CHIỀU"]
        TTS_Q["Priority Audio Queue (voice_io)<br/>Hàng đợi đa mức ưu tiên:<br/>1. EMERGENCY (Preemption ngắt lời tức thì)<br/>2. OBSTACLE (Bíp/Rung d < 1.0m)<br/>3. INFO (Đọc kết quả thuốc/tiền, cooldown 3s)"]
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

    %% Bộ não điều phối
    GATE --> SM
    SM -->|"Trạng thái GUIDANCE / DANGER"| VIS
    SM -->|"Trạng thái MEDICINE"| OCR_MOD
    SM -->|"Trạng thái MONEY"| VND_MOD
    SM -->|"Trạng thái EMERGENCY_SOS"| SOS_MOD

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
- **Trung tâm điều phối:** `Context-Aware Brain State Machine` là hạt nhân quyết định việc kích hoạt pipeline thị giác nào, tránh chạy đồng thời nhiều model nặng gây nghẽn phần cứng.
- **Cơ chế an toàn:** Hàng đợi âm thanh `Priority Audio Queue` đảm bảo các cảnh báo vật cản gần (<1.0m) và lệnh SOS lập tức ngắt lời các câu thông báo thường.
- **Phân định phạm vi:** Các phân hệ theo dõi lối sống dài hạn (`PyOD`) và luồng cảm biến điện thoại được giữ trong mã nguồn nhưng hoãn khỏi kịch bản demo 30/11 để tập trung nguồn lực.
