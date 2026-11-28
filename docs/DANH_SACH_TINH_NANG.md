# Danh sách các tính năng hiện có — nckh-EchoCaree

Tài liệu tổng hợp các phân hệ, API và giao diện đã được triển khai trong mã nguồn của dự án `nckh-EchoCaree`.

---

## 1. Gửi cảnh báo & Kênh thông báo

* **Gửi Email (SMTP):** *Chưa triển khai thực tế.* Trường `email` hiện được lưu trong cơ sở dữ liệu SQLite (`code/api/auth_db.py`) khi đăng ký tài khoản hoặc thêm liên hệ khẩn cấp; trong `code/api/alert_router.py`, kênh `"email"` hiện chỉ ghi nhận trạng thái `"skipped"` hoặc `"blocked_demo"`.
* **WebSocket thời gian thực:** Đẩy cảnh báo và trạng thái hệ thống trực tiếp lên Dashboard Người giám hộ qua `/ws/caregiver`.
* **HTTP Webhook (`CaregiverNotifier`):** Gửi thông báo JSON kèm cơ chế retry giới hạn và che giấu token tới `CAREGIVER_WEBHOOK_URL` (`code/sos_engine/notifier.py`).
* **Bộ phân phối chính sách cảnh báo (`AlertRouter`):**
  * Chuẩn hóa mức độ `INFO` / `WARNING` / `CRITICAL` (tương thích ngược `safe` / `warn` / `danger`).
  * Chống gửi lặp (dedupe/cooldown) theo `(alert_type, source, severity)`.
  * Phân biệt sự kiện thật với dữ liệu diễn tập (`is_demo`, `source`).
  * Xác nhận đã xử lý cảnh báo qua `POST /api/v1/alerts/{event_id}/ack`.

---

## 2. Quét OCR & Kiểm tra an toàn thuốc (Hybrid 3 lớp)

* **Quét OCR hộp/vỉ/đơn thuốc (`code/medicine_ocr/ocr_engine.py`):** Dùng **PaddleOCR** trích xuất tên thuốc, hàm lượng, hạn sử dụng (kiểm tra đầy đủ ngày/tháng/năm) và chuẩn hóa tiếng Việt.
  * Endpoints: `POST /api/v1/medicine/scan-image`, `POST /api/v1/vision/medicine`, `POST /api/v1/medicine/scan`.
* **Kiểm tra an toàn Hybrid 3 lớp (`code/medicine_ocr/medicine_checker.py`):**
  1. **Lớp 1 (OCR + Hồ sơ & Dữ liệu):** Đối chiếu kết quả OCR với hồ sơ dị ứng, đơn thuốc cá nhân và tập dữ liệu VAIPE (`code/medicine_ocr/vaipe_dataset.py`). Nếu không đọc được hạn dùng hoặc độ tin cậy thấp sẽ trả `NEEDS_VERIFICATION`.
  2. **Lớp 2 (ML thị giác local):** Phân loại hình ảnh bao bì/vỉ thuốc bằng model `models/medicine_box_classifier.pth`.
  3. **Lớp 3 (External Vision API Fallback):** Gọi Gemini hoặc OpenAI-compatible API (cấu hình qua `.env`) khi độ tin cậy local thấp.
* **Nhắc uống thuốc & Quản lý đơn thuốc:** Gửi nhắc uống thuốc qua `POST /api/v1/medicine/remind` và thêm/theo dõi đơn thuốc trên Dashboard.

---

## 3. Nhận diện tiền Polymer VNĐ

* **Phân loại mệnh giá (`code/vnd_currency/currency_recognizer.py`):** Nhận diện các mệnh giá tiền Việt Nam (1.000 – 500.000 VNĐ) bằng **MobileNetV3-Small** kết hợp kiểm chứng chéo chữ số mệnh giá qua **PaddleOCR**.
* **Quy tắc an toàn:** Từ chối kết luận khi ảnh trống/lỗi, độ tin cậy thấp hoặc có xung đột giữa CNN và OCR.
* **Endpoint:** `POST /api/v1/vision/currency`.

---

## 4. Thị giác AI & Định hướng trong nhà (`map_vision`)

* **Ước lượng khoảng cách & Vật cản:** Dùng **Depth-Anything-V2** (`code/map_vision/depth_estimator.py`) ước lượng khoảng cách mét tới vật cản qua `POST /api/v1/vision/obstacles` và `/ws/camera`.
* **Định vị mốc cố định trong nhà:** Ước lượng vị trí tương đối theo bản đồ mốc (`code/map_vision/localizer.py`).
* **Kiểm tra sai lệch bản đồ (Drift Detection):** So sánh quan sát với bản đồ JSON tham chiếu (`code/map_vision/drift_detector.py`, endpoint `GET /api/v1/map/status`).
* **Cảnh báo rung (Haptic):** Mô-đun phản hồi rung (`code/map_vision/haptic_alert.py`).

---

## 5. Bộ não điều phối ngữ cảnh (`ContextAwareCoordinator`)

* **Nhận diện chủ động liên tục (`code/context_brain/coordinator.py`):** Tự động điều phối giữa các trạng thái `IDLE`, `NAV_OBSTACLES`, `MEDICINE_SCAN`, `CURRENCY_SCAN`, `EMERGENCY_SOS` mà không cần thao tác thủ công liên tục.
* **Điều phối tầng bậc:** Chống xung đột tài nguyên đa luồng giữa PyTorch, PaddleOCR và MediaPipe.
* **Telemetry thời gian thực:** Theo dõi FPS và độ trễ từng tầng (`gatekeeper_ms`, `vision_ms`, `depth_ms`, `ocr_ms`, `total_ms`) qua `POST /api/v1/brain/process_frame`.

---

## 6. Smart SOS & Kết nối cảm biến điện thoại

* **Quy trình Smart SOS 2 bước (`code/sos_engine/smart_sos.py`):**
  * **Bước 1 (Xác minh):** Bắt đầu đếm ngược xác minh an toàn (15–30s, mặc định 20s qua `SOS_VERIFY_TIMEOUT_SEC`) và hỏi thăm bằng giọng nói (`POST /api/v1/sos/trigger`).
  * **Bước 2 (Leo thang hoặc Hủy):** Chỉ phát còi và gửi gói SOS (kèm GPS và danh bạ người thân theo thứ tự ưu tiên) khi hết thời gian chờ hoặc khi kích hoạt leo thang (`POST /api/v1/sos/escalate`). Người dùng/người giám hộ có thể hủy qua `POST /api/v1/sos/cancel`.
* **Trạm gửi dữ liệu & Camera điện thoại (`web_caregiver/phone_client.html` tại `/phone`):** Kết nối `/ws/phone_stream` để stream camera JPEG nhị phân, gia tốc (`ax, ay, az` truyền vào `process_sensor_message()` để đếm bước & phát hiện nghi ngã), góc nghiêng và GPS trình duyệt (yêu cầu HTTPS trên thiết bị thật). Backend chỉ cấp một socket phone trong mỗi process; máy tiếp theo được báo chờ và tự kết nối lại. *(Các endpoint `/ws/camera` và `/ws/sensors` vẫn được giữ để tương thích ngược; state ứng dụng vẫn theo mô hình một người dùng / một dashboard cục bộ, chưa hỗ trợ nhiều worker hoặc nhiều người dùng độc lập).*
* **Cảnh báo vật cản cự ly gần ($\le 1.0\text{m}$):** Trên luồng live `/ws/phone_stream`, `UnifiedVisionEngine` ước lượng khoảng cách gần đúng theo chiều cao bbox (Pinhole) để giữ tốc độ realtime (còn `Depth-Anything-V2` chạy ở `/api/v1/vision/obstacles` và `/ws/camera`); kết hợp BBox đỏ `#ef4444`, âm thanh TÚT `920Hz`, giọng nói tiếng Việt và rung Haptic `[250, 80, 250]ms` về điện thoại.
* **Tìm kiếm cơ sở y tế bán kính 5km (`code/api/geo_search.py`):** Dùng L1 RAM Spatial Grid Cache + L2 SQLite (tự động nạp seed ban đầu từ `configs/medical_places_sample.json` khi DB trống) và fallback OpenStreetMap Nominatim khi có mạng qua `/api/v1/fast_medical_nearby` và `/api/v1/medical/nearby`.

---

## 7. Theo dõi lối sống (`lifestyle_tracker`)

* **Đánh giá sinh hoạt hàng ngày (`code/lifestyle_tracker/activity_monitor.py`):** Theo dõi quãng đường di chuyển (km/ngày), giờ thức dậy, thời gian bất động ban ngày và tỷ lệ tuân thủ uống thuốc.
* **Phát hiện bất thường bằng PyOD:** Sử dụng mô hình bất thường (IsolationForest / LOF) qua `POST /api/v1/lifestyle/log`, tách mức cảnh báo `NORMAL`, `REMINDER` và `NEEDS_CHECK`.

---

## 8. Tương tác giọng nói (`voice_io`)

* **Nhận diện giọng nói & Ý định (`code/voice_io/stt_engine.py`):** Hỗ trợ PhoWhisper / faster-whisper và phân loại intent (kích hoạt SOS, hủy SOS, lệnh điều hướng).
* **Tổng hợp giọng nói tiếng Việt (`code/voice_io/tts_engine.py`):** Phát phản hồi bằng giọng nói và còi khẩn cấp, kèm endpoint `GET /api/v1/tts`.

---

## 9. Dashboard Người giám hộ & Quản lý tài khoản (`web_caregiver`)

* **Xác thực & Phiên đăng nhập SQLite (`code/api/auth_db.py`):** Đăng ký, đăng nhập (bằng username hoặc email), đăng xuất và kiểm tra phiên hiện tại (`/api/v1/auth/register`, `/api/v1/auth/login`, `/api/v1/auth/logout`, `/api/v1/auth/me`).
* **Hồ sơ y tế số & Liên hệ khẩn cấp:** Lưu và đồng bộ họ tên, tuổi, nhóm máu, bệnh nền, dị ứng và danh bạ người thân ưu tiên (`/api/v1/profile/medical`, `/api/v1/profile/contacts`, `DELETE /api/v1/profile/contacts/{contact_id}`).
* **Bộ 3 Model AI hợp nhất & Tìm đồ vật bằng giọng nói (`code/context_brain/unified_vision_engine.py`):**
  * Kết nối tập trung `models/yolov8s-oiv7.pt` (600+ lớp người & đồ vật), `models/vnd_currency_mobilenet.pth` (Tiền VNĐ + kiểm tra hình học chống Background Bias), và `models/medicine_box_classifier.pth` + `BlisterPackDetector` (Thuốc & Vỉ thuốc), kèm làm mượt theo thời gian (Temporal Stabilization).
  * **Voice Object Finder:** Nhận lệnh giọng nói từ điện thoại hoặc Dashboard, dẫn hướng không gian (trái/thẳng/phải + mét), phát Audio Earcons đa âm sắc (`TURN_LEFT`, `TURN_RIGHT`, `OBJECT_FOUND`, `CHIME_ARRIVED`, `RADAR_PING`), ghim đối tượng (Object Pinning) và neo mốc phục hồi khi mất dấu (Anchor), đồng bộ hủy qua `search_id`.
* **Luồng Video Kép Bất Đồng Bộ (`code/api/server.py`):**
  * **Pipe 1:** Chuyển tiếp byte nhị phân JPEG từ `/ws/phone_stream` sang `/ws/dashboard_feed` không qua Base64.
  * **Pipe 2:** `_phone_ai_worker_loop` chạy AI nền trên frame mới nhất không chặn WebSocket.
* **Giao diện Dashboard (`web_caregiver/index.html`, `web_caregiver/app.js`):**
  * **Tổng quan:** Trạng thái hệ thống, bản đồ nhà, luồng thiết bị, tỷ lệ tuân thủ thuốc, danh sách cảnh báo, vị trí GPS từ điện thoại và radar cơ sở y tế 2–5 km siêu tốc.
  * **Thuốc & Y tế:** Quản lý đơn thuốc 2 chiều, lịch sử quét OCR, hồ sơ y tế và danh bạ khẩn cấp.
  * **Camera AI:** Nhận trực tiếp luồng camera từ điện thoại (`/phone`), vẽ AI HUD Bounding Box, điều khiển Tìm đồ vật bằng giọng nói và theo dõi sinh trắc học/tư thế/bước chân (đã loại bỏ hoàn toàn camera PC).
  * **Minimap trong nhà:** Khung tròn mờ phủ góc dưới preview Camera AI trên dashboard; trang phone không vẽ minimap để giảm tải hiển thị. Dùng map JSON đo thực và cuộn theo tọa độ; marker cần depth metric cùng ít nhất 3 mốc cố định với confidence medium/high. Cần cấu hình `ECHOCARE_INDOOR_MAP`; thiếu map/depth/mốc thì báo trạng thái và ẩn marker. Mặc định `configs/indoor_map.json` chưa có, nên định vị chỉ sẵn sàng sau khi nhập map thật.
  * **Nhật ký:** Đọc log WebSocket lưu từ file JSONL (`GET /api/v1/logs/recent`) và xem cảnh báo đã phát sinh từ luồng hoạt động.
