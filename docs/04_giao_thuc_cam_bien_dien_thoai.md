# Giao thức Truyền Dữ liệu Cảm biến Điện thoại (`/ws/sensors`)

Tài liệu này chốt chuẩn JSON, đơn vị đo và quy tắc xử lý giữa **Thiết bị Điện thoại (Client)** và **Backend FastAPI (`code/api/server.py`)** qua WebSocket.

---

## 1. Điểm kết nối WebSocket
- **Endpoint (Demo Local):** `ws://<IP-LAPTOP>:8000/ws/sensors`
- **Tần suất gửi mẫu khuyến nghị:** `20 Hz – 50 Hz` (mỗi `20–50 ms` gửi 1 gói JSON).
- **Đơn vị gia tốc chuẩn:** **`m/s²`** (hệ SI, trọng lực đứng yên $\approx 9.81\text{ m/s}^2$). Nếu client gửi theo đơn vị `g` thì bắt buộc khai báo `"unit": "g"` để server tự quy đổi.

---

## 2. Cấu trúc JSON gửi từ Điện thoại (Client → Server)

Mỗi thông điệp là 1 JSON object chứa 1 mẫu cảm biến:

```json
{
  "timestamp": 1732135000.25,
  "ax": 0.12,
  "ay": 9.85,
  "az": -0.30,
  "unit": "m/s2",
  "lat": 21.0285,
  "lng": 105.8542
}
```

### Quy tắc kiểm tra dữ liệu (Validation Rules)
| Trường | Bắt buộc | Kiểu & Ràng buộc |
| :--- | :---: | :--- |
| `ax`, `ay`, `az` | **Có** | Số thực hữu hạn (từ chối `null`, chuỗi không ép được số, `bool`, `NaN`, `Infinity`). |
| `timestamp` | Tùy chọn | Số thực không âm (giây, Unix epoch hoặc monotonic). Nếu bỏ trống, server tự lấy thời gian hiện tại. |
| `unit` | Tùy chọn | `"m/s2"` (mặc định) hoặc `"g"`. Mọi giá trị khác bị từ chối. |
| `lat`, `lng` | Tùy chọn | Phải đi theo cặp (có cả 2 hoặc không có cả 2); số thực hữu hạn với `-90 <= lat <= 90` và `-180 <= lng <= 180`. |

> **Xử lý lỗi an toàn:** Nếu 1 mẫu bị sai định dạng, server trả về sự kiện `INVALID_PAYLOAD` kèm lý do cụ thể và **giữ nguyên kết nối WebSocket** (không làm sập kết nối).

---

## 3. Sự kiện có cấu trúc trả về Điện thoại (Server → Client)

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
