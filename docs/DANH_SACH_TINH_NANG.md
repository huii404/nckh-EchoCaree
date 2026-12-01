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
* **Kiểm tra sai lệch bản đồ (Drift Detection):** So sánh quan sát với bản đồ JSON tham chiếu trong pipeline `/ws/camera` (`code/map_vision/drift_detector.py`). Không có UI minimap/map trên dashboard.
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
* **Điện thoại cảm biến (`web_caregiver/phone_client.html` tại `/phone`):** Chỉ hiển thị bước chân cục bộ và gia tốc; gửi mẫu gia tốc qua `/ws/sensors`. Mobile không mở camera/micro/GPS và không chạy AI. Backend tính bộ đếm dùng trong snapshot dashboard và chạy logic fall/SOS hiện có.
* **Camera dashboard PC:** `dashboard_camera.js` xin quyền camera theo thao tác, preview local, gửi JPEG giới hạn nhịp qua `/ws/dashboard_camera`; frame được chuyển tới worker AI backend. Không echo binary preview về dashboard.
* **Cảnh báo vật cản gần:** Pipeline camera dashboard (`/ws/dashboard_camera`) dùng `UnifiedVisionEngine` ước lượng khoảng cách theo bbox; kết quả được đánh dấu là ước tính, không phải số đo đã hiệu chuẩn. Nhánh depth vẫn có trong `/api/v1/vision/obstacles` và `/ws/camera`. Dashboard nhận HUD/kết quả và lời hướng dẫn bằng giọng nói từ client.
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
* **Voice Object Finder:** Nhận lệnh giọng nói từ dashboard PC, dẫn hướng không gian (trái/thẳng/phải), ghim mục tiêu và neo phục hồi khi mất dấu; đồng bộ hủy qua `search_id`. TTS dùng trình duyệt dashboard; hỗ trợ phụ thuộc Web Speech API.
* **Luồng camera AI (`code/api/server.py`):** `/ws/dashboard_camera` nhận JPEG từ dashboard; `_dashboard_ai_worker_loop` chạy AI nền trên frame mới nhất. Preview ở browser local nên server không gửi lại ảnh nhị phân.
* **Giao diện Dashboard (`web_caregiver/index.html`, `web_caregiver/app.js`):**
  * **Tổng quan:** Trạng thái hệ thống, bản đồ nhà, luồng thiết bị, tỷ lệ tuân thủ thuốc, danh sách cảnh báo, vị trí GPS từ điện thoại và radar cơ sở y tế 2–5 km siêu tốc.
  * **Thuốc & Y tế:** Quản lý đơn thuốc 2 chiều, lịch sử quét OCR, hồ sơ y tế và danh bạ khẩn cấp.
  * **Camera AI:** Mở camera máy tính ngay trên dashboard, vẽ HUD Bounding Box và điều khiển tìm vật bằng giọng nói; hiển thị thông số cảm biến điện thoại trong cùng tab.
  * **Minimap:** Đã gỡ khỏi dashboard cùng luồng hiển thị map realtime. Localizer/map backend được giữ cho pipeline vision `/ws/camera`.
  * **Nhật ký:** Đọc log WebSocket lưu từ file JSONL (`GET /api/v1/logs/recent`) và xem cảnh báo đã phát sinh từ luồng hoạt động.
