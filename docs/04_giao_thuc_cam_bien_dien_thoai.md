# Giao thức Truyền Dữ liệu Cảm biến Điện thoại (`/ws/sensors`)

Tài liệu này chốt chuẩn JSON, đơn vị đo và quy tắc xử lý giữa **Thiết bị Điện thoại (Client)** và **Backend FastAPI (`code/api/server.py`)** qua WebSocket.

---

## 1. Điểm kết nối WebSocket
- **Endpoint:** `wss://<host>/ws/sensors` qua HTTPS tunnel hoặc `ws://127.0.0.1:8000/ws/sensors` trên máy local. Cần đăng nhập caregiver trước khi kết nối.
- **Tần suất gửi mẫu khuyến nghị:** `20 Hz – 50 Hz` (mỗi `20–50 ms` gửi 1 gói JSON).
- **Đơn vị gia tốc chuẩn:** **`m/s²`** (hệ SI, trọng lực đứng yên $\approx 9.81\text{ m/s}^2$). Nếu client gửi theo đơn vị `g` thì bắt buộc khai báo `"unit": "g"` để server tự quy đổi.

---

## 2. Cấu trúc JSON gửi từ Web Mobile (Client → Server)

Mỗi thông điệp là 1 JSON object chứa 1 mẫu cảm biến:

```json
{
  "timestamp": 1732135000.25,
  "ax": 0.12,
  "ay": 9.85,
  "az": -0.30,
  "unit": "m/s2"
}
```

### Quy tắc kiểm tra dữ liệu (Validation Rules)
| Trường | Bắt buộc | Kiểu & Ràng buộc |
| :--- | :---: | :--- |
| `ax`, `ay`, `az` | **Có** | Số thực hữu hạn, trị tuyệt đối không quá `1000`; từ chối `null`, chuỗi không ép được số, `bool`, `NaN`, `Infinity`. |
| `timestamp` | Tùy chọn | Số thực không âm để tương thích client; bộ đếm bước dùng thời điểm server nhận mẫu để tránh đồng hồ client làm sai cửa sổ bước/ngã. |
| `unit` | Tùy chọn | `"m/s2"` (mặc định) hoặc `"g"`. Mọi giá trị khác bị từ chối. |
| `lat`, `lng` | Tùy chọn | Phải gửi cả hai; tọa độ hợp lệ được lưu làm vị trí mới nhất của household. |

WebSocket từ chối phiên chưa đăng nhập, message cảm biến lớn hơn `8 KiB` và tốc độ vượt `100` message/giây. Mỗi request API bị giới hạn `1 MiB`; payload ảnh tối đa `5 MiB` và ảnh giải mã tối đa `16 MP`.

> **Xử lý lỗi an toàn:** Nếu 1 mẫu bị sai định dạng, server trả về sự kiện `INVALID_PAYLOAD` kèm lý do cụ thể và **giữ nguyên kết nối WebSocket** (không làm sập kết nối).

## 4. Phân định camera PC và cảm biến mobile

- Trang mobile `/phone` chỉ đọc DeviceMotion: đếm bước cục bộ để hiển thị và gửi gia tốc thô tới `/ws/sensors`.
- Dashboard máy tính xin quyền camera trực tiếp, hiển thị preview tại chỗ và gửi frame JPEG tới `/ws/dashboard_camera`.
- `/ws/dashboard_camera` yêu cầu session đăng nhập caregiver; kết nối không xác thực bị từ chối trước khi cấp slot camera.
- `/ws/dashboard_camera` chỉ nhận frame từ camera PC; kết quả AI được phát về dashboard qua `/ws/dashboard_feed`.
- Không gửi frame camera về mobile, không broadcast frame binary ngược vào dashboard. Dashboard có preview trực tiếp từ camera PC.
- Voice search, khi dùng, chạy trên trình duyệt dashboard; mobile không còn micro, GPS, camera hay hướng/la bàn.

### Giao thức cảm biến (`/ws/sensors`)

Gửi mẫu JSON gia tốc đã mô tả ở mục 2 khoảng 25 Hz. Server kiểm tra đơn vị/thời gian, tự chạy step counter và logic fall/SOS hiện có; dashboard nhận số bước và mẫu gia tốc gần nhất qua `/ws/caregiver`. Mobile không gửi số bước đã đếm lên server để tránh cộng hai lần.

### Kết nối và tương thích

- Camera dashboard giữ một phiên chủ trong một backend process; khóa asyncio bảo vệ cấp slot.
- Khi SOS đang xác minh hoặc đã leo thang, worker dashboard bỏ qua frame AI để ưu tiên tài nguyên cho luồng khẩn cấp.
- Client PC gửi `SET_MODE: auto` và `CAMERA_STATUS: active` khi bắt đầu. Mobile không dùng camera socket và có thể kết nối song song qua `/ws/sensors`.
- Endpoint camera phone cũ đã được gỡ; client dashboard kết nối `/ws/dashboard_camera`.
- Slot camera nằm trong bộ nhớ process. Không bật nhiều Uvicorn worker/instance cho một phiên demo; hệ thống vẫn dùng state dùng chung một người dùng.

### Ghi chú về map

Minimap, map events và các API upload/template/status gắn với UI đó đã bị gỡ. Localizer/map trong backend vẫn được giữ cho pipeline vision độc lập `/ws/camera`, không hiển thị vị trí trong dashboard.

---

## 3. Sự kiện có cấu trúc trả về Web Mobile (Server → Client)

### A. Cập nhật bước chân bình thường (`STEP_UPDATE`)
```json
{
  "event": "STEP_UPDATE",
  "data": {
    "magnitude_ms2": 11.45,
    "filtered_magnitude_ms2": 11.28,
    "step_detected": true,
    "total_steps": 124,
    "distance_km": 0.081,
    "activity_state": "WALKING",
    "fall_suspected": false
  }
}
```

### B. Nghi ngờ té ngã — Chờ xác minh 15–30s (`SOS_VERIFY`)
Chỉ kích hoạt khi phát hiện **va đập mạnh ($\ge 25.0\text{ m/s}^2$) kèm trạng thái bất động ngay sau va đập** (không kích hoạt chỉ từ 1 mẫu nhiễu đơn lẻ):
```json
{
  "event": "SOS_VERIFY",
  "data": {
    "status": "VERIFYING",
    "trigger_reason": "Cảm biến điện thoại phát hiện va đập nghi té ngã",
    "remaining_sec": 20,
    "prompt": "Bạn có ổn không? Nói 'Tôi ổn' trong 20 giây để hủy cảnh báo."
  }
}
```

### C. Mẫu dữ liệu lỗi (`INVALID_PAYLOAD`)
```json
{
  "event": "INVALID_PAYLOAD",
  "error": "Gia tri 'ax' khong hop le (khong chap nhan NaN/Infinity).",
  "data": null
}
```
