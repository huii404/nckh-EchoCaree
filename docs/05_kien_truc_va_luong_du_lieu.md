# Kiến trúc & Luồng Xử lý Dữ liệu (Input – Output Pipeline)

![Luồng xử lý Input/Output và hiệu chỉnh bản đồ](./diagrams/02_luong_xu_ly_io.png)

## 1. Đặc tả Đầu vào (Input)

### 1.1. Giọng nói người dùng (Voice Input)
- **Kênh thu:** Micro trên điện thoại / trình duyệt Web (giai đoạn 1) hoặc micro tích hợp trên thiết bị đeo (giai đoạn 3).
- **Xử lý:** Chuyển đổi giọng nói thành văn bản (Speech-to-Text), trích xuất ý định (Intent) như: *tìm đồ vật*, *hỏi đường đi tới vị trí X*, *kiểm tra vật cản phía trước*.

### 1.2. Bản đồ không gian (Map Input & Calibration)
- **Định dạng hỗ trợ:**
  - Hình ảnh mặt bằng / ảnh chụp tham chiếu không gian.
  - Tệp dữ liệu bản đồ cấu trúc (ví dụ: JSON/YAML lưu tọa độ tương đối và nhãn đồ vật).
- **Nhận diện & Hiệu chỉnh sai lệch:**
  - Khi người thân vô tình đặt lệch đồ vật hoặc bố cục thay đổi, hệ thống so sánh trạng thái hiện tại với bản đồ gốc.
  - Nếu phát hiện sai lệch vượt ngưỡng cho phép, hệ thống cập nhật lại bản đồ tạm thời và thông báo bằng giọng nói để người khiếm thị tránh va chạm.

### 1.3. Cảm biến đo độ rung (Vibration / IMU Sensor)
- Đọc liên tục gia tốc và độ rung bất thường để phát hiện sự cố va vấp hoặc té ngã.

## 2. Đặc tả Đầu ra (Output)

### 2.1. Phản hồi giọng nói (Voice Output)
- Sử dụng Text-to-Speech (TTS) tốc độ phản hồi nhanh, phát âm tiếng Việt tự nhiên, ngắn gọn, ưu tiên hướng dẫn theo hướng đồng hồ hoặc khoảng cách bước chân (ví dụ: *"Ghế đang lệch sang trái 1 bước chân"*).

### 2.2. Cảnh báo khẩn cấp về thiết bị người thân (Caregiver Alert)
- Khi cảm biến rung ghi nhận xung lực bất thường (va chạm mạnh / ngã), hệ thống lập tức đẩy thông báo (Push Notification / WebSocket / SMS) kèm thời điểm và trạng thái về điện thoại hoặc máy tính của người thân.

