# Sơ đồ 5: Dashboard máy tính chính và điện thoại cảm biến phụ

```mermaid
flowchart LR
  subgraph PC["1. Máy tính — Dashboard chính (web_caregiver)"]
    CAM["Camera máy tính<br/>getUserMedia, tự bật khi mở tab"] --> PREVIEW["Preview MediaStream cục bộ"]
    CAM --> SEND["dashboard_camera.js<br/>JPEG tối đa 960px · khoảng 4 FPS"]
    UI["Dashboard 4 tab<br/>YOLO/HUD · thuốc · tiền · tìm vật<br/>thông số · SOS · hồ sơ"]
  end

  subgraph PHONE["2. Điện thoại — /phone, chỉ cảm biến"]
    LOGIN["Đăng nhập caregiver<br/>cùng tài khoản household"] --> MOTION
    MOTION["DeviceMotionEvent"] --> STEP["PhoneStepDetector<br/>bước hiển thị trên mobile"]
    MOTION --> ACC["Gia tốc x/y/z"]
    STEP --> DISPLAY["UI mobile: bước chân"]
    ACC --> DISPLAY2["UI mobile: gia tốc"]
    ACC --> JSON["Telemetry JSON<br/>ax, ay, az, unit, timestamp"]
  end

  subgraph BACKEND["3. FastAPI và AI core"]
    VISION["/ws/dashboard_camera<br/>dashboard camera handler"] --> QUEUE["Latest frame / dashboard AI worker"]
    QUEUE --> CORE["Coordinator + UnifiedVisionEngine<br/>YOLO · OCR thuốc/tiền · tìm vật"]
    SENS["/ws/sensors<br/>validate + step counter + fall/SOS"] --> STATE["Caregiver state / snapshot"]
    CORE --> STATE
  end

  SEND -->|"Binary JPEG — chỉ chiều PC tới backend"| VISION
  CORE -->|"AI_DETECTION / kết quả tìm vật"| UI
  JSON -->|"JSON nhỏ, WebSocket riêng"| SENS
  PREVIEW --> UI
  STATE -->|"/ws/caregiver"| UI
  FEED["/ws/dashboard_feed<br/>AI, trạng thái camera, lệnh tìm vật"] <--> UI
  CORE --> FEED
```

REST API dữ liệu/AI và WebSocket cảm biến/camera yêu cầu session caregiver. Đăng ký chỉ mở cho tài khoản đầu tiên; caregiver chính dùng cùng thông tin đăng nhập trên điện thoại và dashboard.

## Phân định trách nhiệm

- Camera thuộc máy tính đang chạy dashboard. Preview hiển thị trực tiếp trong trình duyệt; server không gửi bản sao JPEG về dashboard.
- Backend tiếp tục chạy các core và tính năng hiện tại. Thay đổi này chuyển **nguồn frame** từ mobile sang PC, không xóa tính năng.
- Điện thoại chỉ xin quyền chuyển động, đếm bước cục bộ và gửi gia tốc thô. Không camera, GPS, micro, hướng/la bàn, voice search hay xử lý AI trên mobile.
- Bước chân dashboard tính từ mẫu gia tốc ở backend; bước trên điện thoại là hiển thị cục bộ, nên hai bộ đếm có thể chênh nhẹ do bộ lọc khác nhau.
- Logic SOS/fall được giữ, nhưng vị trí GPS có thể trống vì mobile không gửi GPS. Minimap/UI map realtime đã bị gỡ; localizer/map core vẫn còn trong pipeline `/ws/camera`.
- Camera và micro tự bật khi mở tab Camera AI; chỉ còn nút bật/tắt camera và micro. Tìm vật nghe lệnh tiếng Việt liên tục qua Web Speech API, phát kết quả tiếng Việt và giới hạn cảnh báo lặp.
- Camera dashboard dùng `/ws/dashboard_camera`, mobile chỉ dùng `/ws/sensors`; route camera gắn với phone đã được gỡ.
