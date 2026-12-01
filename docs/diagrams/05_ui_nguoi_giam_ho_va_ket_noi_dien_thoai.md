# Sơ đồ 5: Kiến trúc Kết nối Thiết bị & Giao diện Dashboard Người giám hộ

```mermaid
flowchart LR
    QR["QR trên Dashboard PC<br/>URL /phone cùng host hiện tại"] -->|Quét bằng điện thoại cùng Wi-Fi| PATIENT
    subgraph PATIENT["1. ĐIỆN THOẠI NGƯỜI KHIẾM THỊ (web_caregiver/phone_client.html tại /phone)"]
        CAM["Camera Điện thoại (HTTPS)<br/>Stream JPEG nhị phân, không chạy AI nặng trên phone"]
        MIC["Micro & Loa / Tai nghe<br/>Tìm đồ vật bằng giọng nói, Audio Earcons, TTS, Haptic"]
        ACC["Cảm biến Gia tốc / Góc nghiêng & GPS<br/>Truyền TELEMETRY & GPS thời gian thực"]
    end

    subgraph SERVER["2. BACKEND PYTHON ML CORE (code/api/server.py — FastAPI)"]
        WS_PHONE["WebSocket /ws/phone_stream<br/>Nhận JPEG + TELEMETRY + GPS + lệnh Voice Search"]
        WS_FEED["WebSocket /ws/dashboard_feed<br/>Chuyển tiếp video Zero-Copy + AI_DETECTION + TELEMETRY"]
        WS_CARE["WebSocket /ws/caregiver<br/>Đẩy snapshot cảnh báo, SOS & trạng thái tổng quan"]
        BRAIN["UnifiedVisionEngine & ContextAwareCoordinator<br/>YOLOv8-OIV7 + Tiền VNĐ + Thuốc + Voice Search"]
        GEO["FastSpatialMedicalSearch<br/>L1 RAM + L2 SQLite (seed từ configs/medical_places_sample.json)"]
        SENSOR["process_sensor_message() & SmartSOS<br/>Đếm bước chân & phát hiện nghi ngã"]
        DB["Demo Event Logger (JSONL) & Auth SQLite<br/>Lưu sự kiện, hồ sơ y tế & tài khoản"]
    end

    subgraph CAREGIVER_UI["3. DASHBOARD NGƯỜI GIÁM HỘ (web_caregiver/ — 4 Tab, bỏ Camera PC)"]
        UI_OVERVIEW["Tab Tổng quan<br/>Trạng thái, bước chân ước tính, cảnh báo cuộn, GPS & Radar y tế"]
        UI_CAM["Tab Camera AI<br/>Nhận luồng video / AI HUD và minimap nhà phủ góc dưới;<br/>Cấu hình sơ đồ thu gọn & cảm biến điện thoại"]
        UI_MED["Tab Thuốc & Y tế<br/>Quản lý đơn thuốc 2 chiều, lịch sử OCR & hồ sơ dị ứng"]
        UI_PROFILE["Tab Hồ sơ & Cài đặt<br/>Hồ sơ, liên hệ & chẩn đoán log WebSocket JSONL"]
    end

    CAM -->|"Binary JPEG"| WS_PHONE
    ACC -->|"TELEMETRY & GPS"| WS_PHONE
    MIC <-->|"Voice Search / TTS"| WS_PHONE

    WS_PHONE -->|"Zero-Copy Pass-through"| WS_FEED
    WS_PHONE -->|"Latest Frame"| BRAIN
    WS_PHONE -->|"ax, ay, az"| SENSOR
    BRAIN -->|"AI_DETECTION"| WS_FEED
    MAPCFG["Map JSON đo thực<br/>ECHOCARE_INDOOR_MAP"] --> LOC["Depth metric + IndoorLandmarkLocalizer<br/>cần ≥3 mốc tin cậy"]
    BRAIN --> LOC
    LOC -->|"INDOOR_MAP + INDOOR_POSITION"| WS_FEED
    SENSOR --> DB
    DB -->|"DASHBOARD_UPDATE"| WS_CARE

    WS_FEED --> UI_CAM
    WS_CARE --> UI_OVERVIEW
    WS_CARE --> UI_MED
    DB --> UI_PROFILE
    GEO --> UI_OVERVIEW
```

## Ghi chú
- Luồng voice search trên `/phone` dùng Web Speech API phía trình duyệt; tính năng phụ thuộc support/quyền micro và HTTPS, có thể cần thao tác chạm đầu tiên. Không dùng faster-whisper backend cho voice search của trang này.
- Giao diện Dashboard (`web_caregiver/`) đã loại bỏ hoàn toàn camera PC (`getUserMedia`); toàn bộ hình ảnh và dữ liệu cảm biến/GPS được truyền từ điện thoại qua `/phone`.
- Tab Camera AI chỉ hiển thị QR khi Dashboard được mở qua HTTPS. Với localhost hoặc HTTP, giao diện hướng dẫn chạy `tools/start_web.ps1` và mở Dashboard bằng URL HTTPS để Android không quét nhầm địa chỉ loopback.
- Camera điện thoại dùng `getUserMedia`, yêu cầu secure context: HTTPS trên LAN hoặc localhost trên chính thiết bị. Truy cập HTTP qua IP LAN không mở được camera trên iOS Safari.
- Điện thoại chạy duy nhất mode tự động; trang gửi `SET_MODE: auto` khi WebSocket kết nối. GPS bắt đầu theo dõi tự động bằng `watchPosition` sau khi người dùng cấp quyền; tọa độ mới nhất được gửi lại khi WebSocket kết nối lại.
- Trên Windows, `tools/start_phone_tunnel.ps1` mở FastAPI loopback nếu cần rồi tạo URL HTTPS tạm bằng `cloudflared.exe`; yêu cầu xác nhận `PUBLIC`, và Ctrl+C sẽ dừng tiến trình do script tạo. Quick Tunnel vẫn công khai server với mọi người có URL.
- Các endpoint `/ws/camera` và `/ws/sensors` vẫn được giữ trong `server.py` để tương thích ngược với các bài kiểm thử cũ.
- Minimap tròn phủ góc dưới preview camera trên dashboard. Map JSON chứa tường cố định, kích thước phòng và vị trí khởi đầu; chấm đỏ di chuyển theo bước chân và hướng điện thoại, va chạm với tường phát cảnh báo. Map test có tọa độ tổng hợp; vị trí là ước lượng có sai số tích lũy. Phòng vượt vùng nhìn thì map cuộn theo vị trí.
- Marker tròn có chỉ hướng theo điện thoại; không còn nút thử bốn hướng. Tab Camera AI nạp JSON hoặc CSV theo biểu mẫu cột cố định, server kiểm tra rồi lưu JSON. Tường là đoạn thẳng liền hoặc đứt; đồ nội thất là hình chữ nhật hoặc tròn theo tọa độ mét. Dashboard PC không phát voice/bíp; âm thanh cảnh báo ở điện thoại.
- Hướng mũi tên là hướng la bàn của điện thoại; dịch chuyển chấm là dead reckoning từ bước chân theo heading đó. Logic giả định điện thoại đang cầm cùng hướng đi của người dùng. Nếu xoay điện thoại khi vẫn đi thẳng, vector bước có thể quay theo máy và trông như đi ngược/lệch; đây không phải heading cơ thể hay ý định di chuyển.

- Trên điện thoại, micro xanh dương khi chờ và xanh lá khi trình duyệt báo tiếng nói/đang xử lý. Bộ đếm bước mobile chỉ cộng sau chuỗi ba đỉnh gia tốc có nhịp, cần kiểm chứng trên máy thật.

- Luồng tìm vật ghim mục tiêu sau hai phát hiện liên tiếp phù hợp, báo chưa chắc/chưa thấy và hạn chế lời nhắc lặp; người dùng chủ động kết thúc. Vị trí theo khung hình chỉ mang tính hỗ trợ, không phải dẫn đường hoặc khoảng cách đã kiểm chứng.
