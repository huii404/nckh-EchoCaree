# Sơ đồ 7: Bộ não Điều phối Ngữ cảnh (Context Brain) & Hàng đợi Âm thanh Ưu tiên (TTS Queue)

> Sơ đồ này mô tả chi tiết logic điều phối trạng thái thông minh ([code/context_brain/coordinator.py](../../code/context_brain/coordinator.py)) và hàng đợi âm thanh đa mức ưu tiên ([code/voice_io/tts_engine.py](../../code/voice_io/tts_engine.py)). Đây là hạt nhân tích hợp chính tạo nên điểm khác biệt của EchoCaree.

```mermaid
flowchart TD
    subgraph INPUT_STREAM["Luồng Dữ liệu Đầu vào"]
        FRAME["Frame ảnh liên tục (Camera)"]
        VOICE_CMD["Lệnh giọng nói / Từ khóa STT"]
        SOS_TRIGGER["Nút khẩn cấp / Báo động ngã"]
    end

    subgraph GATEKEEPER["Bộ lọc Nhanh (Fast Scene Gatekeeper)"]
        ANALYSIS["Phân tích nhanh đặc trưng ảnh (OpenCV / Color / Edge)<br/>& Bắt từ khóa ý định (Regex / Heuristic)"]
        ANALYSIS --> COND{"Điều kiện nhận diện"}
        COND -->|"Từ khóa 'cứu tôi' / SOS"| EV_SOS["Sự kiện: EMERGENCY_TRIGGERED"]
        COND -->|"Tỷ lệ vùng chữ/bao bì cao hoặc lệnh 'đọc thuốc'"| EV_MED["Sự kiện: MEDICINE_PRESENT"]
        COND -->|"Màu sắc/tỷ lệ tờ tiền hoặc lệnh 'tiền gì'"| EV_MONEY["Sự kiện: MONEY_PRESENT"]
        COND -->|"Khoảng cách vật cản < 1.0m"| EV_DANGER["Sự kiện: CRITICAL_OBSTACLE"]
        COND -->|"Không gian trống / di chuyển"| EV_GUIDE["Sự kiện: CLEAR_PATH"]
    end

    subgraph STATE_MACHINE["Máy Trạng Thái 6 Pha (Context-Aware State Machine)"]
        STATE_IDLE["1. IDLE<br/>(Chờ tương tác / Tiết kiệm tài nguyên)"]
        STATE_GUIDE["2. GUIDANCE<br/>(Định hướng di chuyển & mốc nhà)"]
        STATE_MED["3. MEDICINE<br/>(Kích hoạt PaddleOCR & Phân loại vỉ/hộp)"]
        STATE_MONEY["4. MONEY<br/>(Kích hoạt MobileNet VNĐ & OCR số)"]
        STATE_DANGER["5. DANGER<br/>(Phát hiện vật cản nguy hiểm < 1.0m)"]
        STATE_SOS["6. EMERGENCY_SOS<br/>(Đóng băng model thị giác, phát còi & đếm ngược)"]

        STATE_IDLE -->|"Frame mới / Bắt đầu đi"| STATE_GUIDE
        STATE_GUIDE -->|"Phát hiện thuốc"| STATE_MED
        STATE_GUIDE -->|"Phát hiện tiền"| STATE_MONEY
        STATE_GUIDE -->|"Vật cản quá gần"| STATE_DANGER
        STATE_MED -->|"Xong / Chụp cảnh mới"| STATE_GUIDE
        STATE_MONEY -->|"Xong / Thu tiền về"| STATE_GUIDE
        STATE_DANGER -->|"Đã lùi lại an toàn"| STATE_GUIDE

        %% SOS ngắt toàn bộ
        STATE_IDLE -.->|"SOS"| STATE_SOS
        STATE_GUIDE -.->|"SOS"| STATE_SOS
        STATE_MED -.->|"SOS"| STATE_SOS
        STATE_MONEY -.->|"SOS"| STATE_SOS
        STATE_DANGER -.->|"SOS"| STATE_SOS
    end

    subgraph AUDIO_PRIORITY_QUEUE["Hàng đợi Âm thanh Đa mức Ưu tiên (Priority Audio Queue)"]
        P0["Mức 0: EMERGENCY (Khẩn cấp cao nhất)<br/>Preemption: Ngắt lời ngay lập tức mọi âm thanh đang phát!"]
        P1["Mức 1: OBSTACLE (Vật cản nguy hiểm)<br/>Phát tiếng còi/rung/TTS ngắn; ngắt câu thông báo thường"]
        P2["Mức 2: INFO (Thông tin hướng dẫn)<br/>Đọc tên thuốc, mệnh giá tiền, hướng dẫn mốc phòng;<br/>Cơ chế Cooldown 3s chống nói liên tục gây phiền"]
    end

    %% Nối đầu vào với Gatekeeper
    FRAME --> ANALYSIS
    VOICE_CMD --> ANALYSIS
    SOS_TRIGGER --> STATE_SOS

    %% Nối Gatekeeper với State Machine
    EV_SOS --> STATE_SOS
    EV_MED --> STATE_MED
    EV_MONEY --> STATE_MONEY
    EV_DANGER --> STATE_DANGER
    EV_GUIDE --> STATE_GUIDE

    %% Nối State Machine với Audio Queue
    STATE_SOS --> P0
    STATE_DANGER --> P1
    STATE_MED --> P2
    STATE_MONEY --> P2
    STATE_GUIDE --> P2
```

## Các Quy tắc Vận hành Cốt lõi
1. **Phân luồng thông minh (On-demand Activation):**
   - Chỉ khi chuyển sang trạng thái `MEDICINE` thì mô-đun OCR nặng mới được nạp vào xử lý.
   - Khi kích hoạt `EMERGENCY_SOS`, hệ thống lập tức **đóng băng (freeze) các model thị giác** để dồn 100% CPU/RAM phục vụ xử lý âm thanh cấp cứu và phát tín hiệu cảnh báo.
2. **Cơ chế ngắt lời khẩn cấp (Preemption):**
   - Khi đang phát câu đọc dài về hướng dẫn sử dụng thuốc mà xuất hiện vật cản bất ngờ ($<1.0\text{m}$) hoặc lệnh SOS, âm thanh `INFO` sẽ bị hủy ngay lập tức để phát tín hiệu nguy hiểm.
