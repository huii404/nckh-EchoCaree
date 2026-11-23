# TÀI LIỆU KỸ THUẬT CHI TIẾT (`nckh-EchoCaree`): NỀN TẢNG WEB – APP – PYTHON ML HỖ TRỢ NGƯỜI KHIẾM THỊ & BỘ NÃO ĐIỀU PHỐI NGỮ CẢNH

> **Tên dự án chính thức:** **`nckh-EchoCaree`** — bao quát Thị giác không gian, An toàn Thuốc, Tài chính VNĐ, Bộ não Điều phối Ngữ cảnh & An toàn Smart SOS.

## 1. Định hướng Sản phẩm (Thuần Phần mềm – Web – App, Khả thi cao)

Dự án tập trung giải quyết bài toán tự chủ sinh hoạt và an toàn cho người khiếm thị sống độc lập bằng **Web, Mobile App và Python Machine Learning** trên chính chiếc điện thoại hoặc camera sẵn có — **không phụ thuộc vào thiết bị y tế đo bên trong cơ thể** (đã loại bỏ nhịp tim, huyết áp, tiếng ho, đồng hồ chuyên dụng để đảm bảo tính thực tế và độ chính xác). Trong giai đoạn demo, máy tính chạy `FastAPI` + Python ML Core điều phối nhận diện trực tiếp qua Webcam/Camera và WebSocket với độ trễ tối ưu.

> Xem trọn bộ 7 sơ đồ chuẩn Mermaid tại `docs/diagrams/`:
> - [01_kien_truc_tong_the.md](./docs/diagrams/01_kien_truc_tong_the.md): Kiến trúc tổng thể toàn hệ thống.
> - [02_smart_sos_sequence.md](./docs/diagrams/02_smart_sos_sequence.md): Luồng xác minh đếm ngược SOS 15–30 giây.
> - [03_distance_estimation_flow.md](./docs/diagrams/03_distance_estimation_flow.md): Ước lượng khoảng cách mét & đối chiếu mốc nhà.
> - [04_training_pipeline.md](./docs/diagrams/04_training_pipeline.md): Quy trình dữ liệu và huấn luyện mô hình.
> - [05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md](./docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md): Kết nối và giao diện Dashboard Người giám hộ.
> - [06_pham_vi_demo_30_11.md](./docs/diagrams/06_pham_vi_demo_30_11.md): Phạm vi chốt cứng cho buổi demo 30/11/2026.
> - [07_context_brain_state_machine.md](./docs/diagrams/07_context_brain_state_machine.md): Máy trạng thái 6 pha & Hàng đợi TTS đa mức ưu tiên.
>
> Xem chi tiết dữ liệu huấn luyện & nguồn dataset uy tín tại:
> - [03_du_lieu_va_nguon_train_data.md](./docs/03_du_lieu_va_nguon_train_data.md)
>
> **Phạm vi demo 30/11/2026:** Tập trung 4 luồng chính (Vật cản gắn với map nhà JSON, Thuốc & OCR, Tiền VNĐ, Voice TTS/Cảnh báo hai phía). Lifestyle/PyOD là hướng nghiên cứu mở rộng có sẵn code nhưng hoãn khỏi checklist demo.

## 2. Đặc tả Các Phân hệ Chức năng Cốt lõi & Bộ não Điều phối

> **Dashboard caregiver:** Màn hình Tổng quan ưu tiên cảnh báo cần chú ý và vị trí gần nhất; nhãn kết nối phân biệt rõ dữ liệu thiết bị thực (`LIVE DEVICE`) với dữ liệu thử nghiệm (`DEMO DATA`). Banner SOS nêu trạng thái xác minh/leo thang và thời điểm bắt đầu. Tab Camera AI tích hợp Telemetry HUD realtime (State, FPS, Latency ms).

| Phân hệ | Đầu vào (Input) | Logic xử lý & Đầu ra (Output) |
| :--- | :--- | :--- |
| **1. Định hướng, Định vị mốc, Đo khoảng cách (mét) & Cảnh báo Rung** | Giọng nói + Camera điện thoại/PC + Sơ đồ nhà (`indoor_map_sample.json`) | `MediaPipe` nhận diện đồ vật + `Depth-Anything-V2-Small` (Metric Indoor) đo khoảng cách mét + `IndoorLandmarkLocalizer` ước lượng vị trí tương đối từ mốc cố định + **Cảnh báo Rung (Haptic) / tiếng bíp dồn dập** khi vật cản `< 1.0–1.5m` → Tự động chuyển State Machine sang `DANGER` để ngắt các câu đọc thường. |
| **2. Quản lý & Nhận diện thuốc (Hybrid OCR + ML + API)** | Camera chụp hộp/vỉ/đơn thuốc + Lịch uống thuốc | **Lớp 1:** `PaddleOCR` đọc tên thuốc, liều dùng, HSD đầy đủ ngày/tháng/năm & đối chiếu dị ứng. **Lớp 2:** ML phân loại bao bì vỉ/hộp quen thuộc (`medicine_box_classifier.pth`). **Lớp 3:** Fallback Vision API khi cần. **Quy tắc an toàn:** Nếu ảnh mờ, thiếu HSD hoặc xung đột $\rightarrow$ trả `NEEDS_VERIFICATION`, tuyệt đối không tự ý kết luận an toàn. |
| **3. Nhận diện Mệnh giá Tiền Việt Nam (VNĐ)** | Camera chụp/quét tờ tiền polymer (10k–500k VNĐ) | Phân loại visual qua CNN nhẹ MobileNetV3 kết hợp kiểm chứng chữ số qua PaddleOCR $\rightarrow$ Đọc to mệnh giá tờ tiền và hỗ trợ tính năng cộng tổng nhiều tờ (`sum_notes`). Từ chối khi CNN và OCR mâu thuẫn. |
| **4. Bộ não Điều phối Ngữ cảnh & Audio TTS Ưu tiên** *(Trọng tâm cốt lõi)* | Frame camera liên tục + Lệnh giọng nói + Khoảng cách vật cản | `ContextAwareCoordinator`: Máy trạng thái 6 pha (`IDLE`, `GUIDANCE`, `MEDICINE`, `MONEY`, `DANGER`, `EMERGENCY_SOS`) tự động bật/tắt module AI theo ngữ cảnh. Hàng đợi âm thanh `Priority Audio Queue` (`EMERGENCY` > `OBSTACLE` > `INFO`) với cơ chế ngắt lời tức thì (Preemption) và Cooldown 3s. |
| **5. Smart SOS Đa tầng & Xác minh Khẩn cấp** | Từ khóa khẩn cấp (`faster-whisper`) / Nút khẩn cấp / Tín hiệu té ngã | Xác minh **15–30 giây** bằng giọng nói chống báo động giả. Nếu không phản hồi: đóng băng model thị giác, phát còi lớn + đọc to Hồ sơ y tế số tại chỗ, đồng thời đẩy cảnh báo khẩn cấp lên Dashboard Người giám hộ qua WebSocket/Webhook. |
| **6. Theo dõi Lối sống bên ngoài (Lifestyle Tracking)** *(Nhánh mở rộng)* | Dữ liệu sinh hoạt CSV 14–30 ngày + Cảm biến gia tốc điện thoại | `StepCounter` đếm bước/km lọc rung tay & phát hiện ngã; `LifestyleMonitor` + `PyOD` (IForest/LOF) học không giám sát phát hiện bất thường sinh hoạt dài hạn. *(Giữ mã nguồn, hoãn khỏi kịch bản demo 30/11).* |

## 3. Danh sách 6 Repo GitHub Core Đạt Chuẩn (Active + Permissive License)

Chi tiết đánh giá & file `README.md` gốc xem tại [REVIEW_TONG_HOP_CORE_REPOS.md](./docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md):

| Repository GitHub | Stars / Giấy phép | Vai trò làm nền/bàn đạp |
| :--- | :--- | :--- |
| `fastapi/fastapi` | 104.9k \| **MIT** | Backend Python REST & WebSocket kết nối Camera, Dashboard Người giám hộ & Pipeline AI (`code/api/server.py`). |
| `PaddlePaddle/PaddleOCR` | 92.9k \| **Apache-2.0** | Đọc hộp thuốc, đơn thuốc tiếng Việt & chữ số tiền VNĐ (`code/medicine_ocr/ocr_engine.py`). |
| `google-ai-edge/mediapipe` | 37.7k \| **Apache-2.0** | Nhận diện đồ vật, định vị vật cản Trái/Giữa/Phải & mốc phòng (`code/map_vision/drift_detector.py`). |
| `DepthAnything/Depth-Anything-V2` | 9.1k \| **Apache-2.0** | Đo khoảng cách mét vùng lõi vật cản trong nhà (`code/map_vision/depth_estimator.py`). |
| `SYSTRAN/faster-whisper` | 26.8k \| **MIT** | Nhận diện giọng nói tiếng Việt (STT) & bắt lệnh SOS offline (`code/voice_io/stt_engine.py`). |
| `yzhao062/pyod` | 10.0k \| **BSD-2-Clause** | Mô hình học không giám sát phân tích bất thường lối sống (`code/lifestyle_tracker/activity_monitor.py`). |
