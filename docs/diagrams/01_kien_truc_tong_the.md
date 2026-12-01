# Sơ đồ 1: Kiến trúc tổng thể hiện tại

```mermaid
flowchart TB
  subgraph CLIENTS["Client web"]
    PC["Dashboard PC<br/>Client chính: Camera AI, YOLO/HUD,<br/>thuốc, tiền, tìm vật, map, hồ sơ, SOS"]
    PHONE["Web mobile /phone<br/>Client cảm biến phụ:<br/>bước chân + gia tốc"]
    PC_CAM["Camera PC · preview local"]
    PHONE_S["DeviceMotionEvent<br/>PhoneStepDetector + gia tốc"]
    PC_CAM --> PC
    PHONE_S --> PHONE
  end

  subgraph BACKEND["FastAPI backend"]
    API["REST API<br/>auth · profile · medicine · SOS · geo · map"]
    CAM_WS["/ws/dashboard_camera<br/>frame ingestion + latest-frame queue"]
    SENSOR_WS["/ws/sensors<br/>validate + server-side step/fall logic"]
    AI["Context / Vision pipeline<br/>YOLO · OCR thuốc/tiền · depth/map · search"]
    STATE["Caregiver state + SQLite/event log"]
    CAM_WS --> AI
    SENSOR_WS --> STATE
    AI --> STATE
    API <--> STATE
  end

  PC_CAM -->|"JPEG binary, giới hạn nhịp"| CAM_WS
  PHONE_S -->|"JSON gia tốc, khoảng 25 Hz"| SENSOR_WS
  AI -->|"AI results / voice-search results"| PC
  STATE -->|"/ws/caregiver snapshots"| PC
  STATE -->|"latest steps + acceleration"| PC
  API --> PC
```

## Phạm vi và giới hạn

- Dashboard PC là client chính, tự mở camera, preview tại trình duyệt và gửi frame cho backend AI. Ảnh không được echo trở lại dashboard qua feed.
- Mobile chỉ cung cấp số bước cục bộ và gia tốc; backend tính bước riêng từ gia tốc nhận được để cập nhật dashboard/SOS. Hai bộ đếm có thể lệch nhẹ vì thuật toán chạy ở hai nơi.
- SOS/fall logic vẫn có, nhưng vị trí GPS có thể trống vì phone client không còn gửi GPS. Bản đồ và API được giữ; dead-reckoning cần heading nên không thể cập nhật vị trí chỉ với bước + gia tốc.
- Các module AI và tính năng còn lại vẫn nằm trong backend; lần tái cơ cấu này thay nguồn camera, không xóa chức năng sản phẩm.
- Đây vẫn là prototype demo. Kết quả model, cảnh báo, map và thông số cảm biến cần kiểm chứng trên thiết bị/dữ liệu thật.
- Chi tiết kết nối UI xem [Sơ đồ 5](05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md).
