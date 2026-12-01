# Luồng camera từ dashboard PC và AI backend

> Tài liệu mô tả kiến trúc hiện tại sau khi chuyển nguồn camera từ mobile sang dashboard máy tính. Thay đổi này không gỡ model hay tính năng.

## 1. Phân vai thiết bị

- Dashboard PC tự mở camera bằng `getUserMedia()` khi người dùng mở tab Camera AI; preview chạy trực tiếp trong phần tử video tại máy. Người dùng có thể tắt/bật lại camera bằng nút điều khiển.
- `dashboard_camera.js` gửi frame JPEG mới nhất tới `/ws/dashboard_camera`, giới hạn chiều rộng 960 px, chất lượng JPEG 0.68 và nhịp khoảng 4 FPS. Nếu buffer WebSocket cao thì bỏ frame để không tích lũy độ trễ.
- Điện thoại mở `/phone`, chỉ đọc DeviceMotion để đếm bước cục bộ và gửi gia tốc thô tới `/ws/sensors`.
- Backend tiếp tục chạy pipeline vision/map core, OCR thuốc/tiền, tìm vật, alert/SOS và caregiver API. Minimap/map feed dashboard đã được gỡ.

## 2. Luồng ảnh

```mermaid
sequenceDiagram
  participant PC as Dashboard PC
  participant WS as /ws/dashboard_camera
  participant AI as AI worker
  participant FEED as /ws/dashboard_feed
  PC->>PC: Mở camera + preview local
  loop khoảng 4 frame/giây
    PC->>WS: JPEG mới nhất (binary)
    WS->>AI: Latest-frame queue
    AI-->>FEED: AI_DETECTION / status tìm vật
    FEED-->>PC: Kết quả để vẽ HUD / phát lời hướng dẫn
  end
```

Handler `/ws/dashboard_camera` nhận riêng frame từ dashboard PC. Worker AI dùng frame mới nhất và giữ hợp đồng kết quả hiện có. Backend không broadcast từng ảnh binary về dashboard vì trình duyệt PC đã có preview nguồn.

## 3. Luồng cảm biến

Điện thoại gửi `{ax, ay, az, unit, timestamp}` tới `/ws/sensors` theo khoảng 25 Hz. Backend validate finite values/đơn vị, chạy step counter hiện tại, cập nhật `latest_sensor` và `latest_lifestyle`, rồi gửi snapshot qua `/ws/caregiver`. Mobile không gửi số bước tổng tới backend; dashboard dùng bộ đếm server để tránh cộng trùng. Bộ đếm mobile vẫn hiển thị cục bộ và có thể khác nhẹ do detector độc lập.

## 4. Những gì giữ nguyên

YOLO/vật cản, tìm vật, nhận diện tiền, OCR/kiểm tra thuốc, map core cho endpoint camera riêng, hồ sơ, nhắc thuốc, SOS, tài khoản và API caregiver không bị xóa. Minimap/dashboard map UI và map events đã gỡ. Voice search tiếng Việt được điều khiển từ dashboard; TTS đặt ngôn ngữ `vi-VN`. Điện thoại không còn camera/micro/GPS/orientation UI.

## 5. Tải và giới hạn

Luồng vẫn truyền ảnh từ PC tới backend vì suy luận hiện tại ở Python; đổi camera nguồn không biến AI thành xử lý cục bộ trên trình duyệt. Việc giới hạn frame, bỏ frame khi buffer bận và preview local tránh lưu hàng đợi ảnh cũ và tránh một lượt broadcast ảnh ngược. Kết quả phụ thuộc mạng PC–backend, camera, model và thiết bị chạy server; chưa có benchmark mới từ thay đổi này.
