# TÀI LIỆU KỸ THUẬT CHI TIẾT: NỀN TẢNG WEB – APP – PYTHON ML HỖ TRỢ NGƯỜI KHIẾM THỊ & THEO DÕI LỐI SỐNG

> **⚠️ Ghi nhận Đổi tên Dự án (Ưu tiên gấp):** Tên tạm `Wayfinder` trùng với chuẩn quốc tế **Wayfindr** (Anh) và chỉ mô tả phần dẫn đường. Cần đổi sang tên bao quát cả Thị giác, Thuốc & An toàn (đề xuất: **SightCare**, **AnTamAI**, hoặc **SafeSight**).

## 1. Định hướng Sản phẩm (Thuần Phần mềm – Web – App, Khả thi cao)

Dự án tập trung giải quyết bài toán tự chủ sinh hoạt và an toàn cho người khiếm thị sống độc lập bằng **Web, Mobile App và Python Machine Learning** trên chính chiếc điện thoại sẵn có — **không phụ thuộc vào thiết bị y tế đo bên trong cơ thể** (đã loại bỏ nhịp tim, huyết áp, tiếng ho, đồng hồ chuyên dụng để đảm bảo tính thực tế và độ chính xác). Trong giai đoạn demo, điện thoại có thể stream Camera HD & Cảm biến gia tốc/GPS qua **WebSocket** về máy tính chạy `FastAPI` + Python ML Core.

> Xem sơ đồ chuẩn Mermaid tại `docs/diagrams/`:
> - [01_kien_truc_tong_the.md](./docs/diagrams/01_kien_truc_tong_the.md)
> - [02_smart_sos_sequence.md](./docs/diagrams/02_smart_sos_sequence.md)
> - [03_distance_estimation_flow.md](./docs/diagrams/03_distance_estimation_flow.md)
> - [04_training_pipeline.md](./docs/diagrams/04_training_pipeline.md)
> - [05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md](./docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md)
>
> Xem chi tiết dữ liệu huấn luyện & nguồn dataset uy tín tại:
> - [03_du_lieu_va_nguon_train_data.md](./docs/03_du_lieu_va_nguon_train_data.md)

## 2. Đặc tả 5 Phân hệ Chức năng Cốt lõi

| Phân hệ | Đầu vào (Input) | Logic xử lý & Đầu ra (Output) |
| :--- | :--- | :--- |
| **1. Định hướng, Định vị mốc, Đo khoảng cách (mét) & Cảnh báo Rung** | Giọng nói + Camera điện thoại/PC + Sơ đồ nhà (`indoor_map_sample.json`) | `MediaPipe` nhận diện đồ vật + `Depth-Anything-V2-Small` (Metric Indoor) đo khoảng cách mét + `IndoorLandmarkLocalizer` ước lượng vị trí tương đối từ mốc cố định + **Cảnh báo Rung (Haptic) / tiếng bíp tần số tăng dần** khi vật cản `< 1.0–1.5m` (nhanh hơn đọc TTS dài) → Đọc hướng & số mét. |
| **2. Quản lý & Nhận diện thuốc (Hybrid OCR + ML + API)** | Camera chụp hộp/vỉ/đơn thuốc + Lịch uống thuốc | **Lớp 1:** `PaddleOCR` (Apache-2.0) đọc tên thuốc, liều dùng, HSD (đầy đủ ngày/tháng/năm) & đối chiếu dị ứng/đơn thuốc. **Lớp 2:** ML phân loại ảnh bao bì hộp thuốc quen thuộc. **Lớp 3:** Fallback External Vision API khi độ tin cậy local thấp. Nhắc uống thuốc 2 chiều & đồng bộ nhật ký cho người thân. |
| **3. Theo dõi Lối sống bên ngoài (Lifestyle Tracking)** | Cảm biến gia tốc/GPS điện thoại (WebSocket) + Nhật ký tương tác & uống thuốc | `PhoneSensorStepCounter` đếm bước/km & phát hiện va đập té ngã; `LifestyleMonitor` + **`PyOD`** phân tích chuỗi 7–14 ngày (km/ngày, giờ thức/ngủ, bất động ban ngày có lọc trạng thái đang sạc, tỷ lệ uống thuốc) để hỏi thăm sớm và báo người thân. |
| **4. Smart SOS Đa tầng & Hồ sơ y tế số** | Té ngã (gia tốc điện thoại) / Từ khóa khẩn cấp (`faster-whisper`) / Bất thường sinh hoạt | Xác minh **15–30 giây** lọc báo động giả. Nếu không phản hồi: phát còi + đọc to Hồ sơ y tế số (nhóm máu, bệnh nền, thuốc đang dùng, dị ứng) tại chỗ, đồng thời leo thang gửi GPS + Hồ sơ y tế số theo thứ tự ưu tiên tới Dashboard/App người giám hộ. |
| **5. Nhận diện Mệnh giá Tiền Việt Nam (VNĐ) *(Mới bổ sung)*** | Camera chụp/quét tờ tiền polymer (10k–500k VNĐ) | Mô hình phân loại ảnh nhẹ (`MobileNet` / `EfficientNet`) kết hợp kiểm tra số mệnh giá qua OCR → Đọc to mệnh giá tờ tiền và tổng tiền giúp người khiếm thị mua bán độc lập. |

## 3. Danh sách 6 Repo GitHub Core Đạt Chuẩn (Active + Permissive License)

Chi tiết đánh giá & file `README.md` gốc xem tại [REVIEW_TONG_HOP_CORE_REPOS.md](./docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md):

| Repository GitHub | Stars / Giấy phép | Vai trò làm nền/bàn đạp |
| :--- | :--- | :--- |
| `fastapi/fastapi` | 104.9k \| **MIT** | Backend Python REST & WebSocket kết nối Điện thoại, Dashboard Người giám hộ & Python ML Core (`code/api/server.py`). |
| `yzhao062/pyod` | 10.0k \| **BSD-2-Clause** | Phát hiện bất thường lối sống (`code/lifestyle_tracker/activity_monitor.py`). |
| `SYSTRAN/faster-whisper` | 26.8k \| **MIT** | Nhận diện giọng nói (STT) & từ khóa SOS (`code/voice_io/stt_engine.py`). |
| `PaddlePaddle/PaddleOCR` | 92.9k \| **Apache-2.0** | Đọc hộp thuốc & đơn thuốc tiếng Việt (`code/medicine_ocr/ocr_engine.py`). |
| `DepthAnything/Depth-Anything-V2` | 9.1k \| **Apache-2.0** | Đo khoảng cách mét trong nhà (`code/map_vision/depth_estimator.py`). |
| `google-ai-edge/mediapipe` | 37.7k \| **Apache-2.0** | Nhận diện đồ vật & sai lệch bản đồ (`code/map_vision/drift_detector.py`). |
