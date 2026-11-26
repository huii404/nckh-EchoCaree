# Kiến Trúc Video Stream Kép & Tối Ưu Core AI

> **Vị trí triển khai chính:** [`code/api/server.py`](file:///g:/Code/nckh-EchoCaree/code/api/server.py), [`code/context_brain/unified_vision_engine.py`](file:///g:/Code/nckh-EchoCaree/code/context_brain/unified_vision_engine.py), [`code/api/echocaree_core.cpp`](file:///g:/Code/nckh-EchoCaree/code/api/echocaree_core.cpp)

---

## 1. Kiến trúc Thin Client (Mobile) + PC Server
- **Điện thoại (`web_caregiver/phone_client.html`):** Chỉ làm nhiệm vụ thu camera JPEG nhị phân, cảm biến gia tốc/góc nghiêng (Dual Tilt Engine), GPS và phát âm thanh/rung Haptic. Không chạy model AI nặng trên trình duyệt mobile (tránh nóng máy, tụt FPS, cạn pin).
- **PC Server (`code/api/server.py`):** Đảm nhiệm toàn bộ suy luận AI (YOLOv8-OIV7, MobileNetV3 Tiền VNĐ, Medicine CNN/BlisterPackDetector) với độ chính xác FP16/FP32.

---

## 2. Luồng Kép Bất Đồng Bộ (Zero-Copy Dual-Pipe)
1. **Pipe 1 (Video Pass-through):** Điện thoại gửi raw JPEG Blob qua `/ws/phone_stream` $\rightarrow$ server chuyển tiếp thẳng `send_bytes()` sang `/ws/dashboard_feed` (không encode Base64, tiết kiệm ~33% băng thông, giữ video mượt 15–20 FPS).
2. **Pipe 2 (Async AI Worker):** `_phone_ai_worker_loop` luôn lấy **khung hình mới nhất** (`_latest_phone_frame`) chạy AI ở thread nền (`asyncio.to_thread`), không bao giờ chặn vòng lặp nhận WebSocket hay làm khựng lệnh hủy `CANCEL_SEARCH`.

---

## 3. Tối ưu C++ Core (`echocaree_core.cpp` / `cpp_core.py`)
- **Sensor Batch & Fall Detection:** Lọc EMA + phát hiện bước chân + phát hiện té ngã 2 pha ở C++ (`sensor_process_batch`).
- **Depth ROI Median:** Tính trung vị độ sâu bằng `std::nth_element` nhanh gấp ~1.9x so với `np.median` Python.
- **TrafficController:** Hàng đợi 2 làn (`LANE_INTERACTIVE` / `LANE_CAMERA_BG`) giữ frame mới nhất, triệt tiêu độ trễ tích lũy.
