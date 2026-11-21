# Biên bản Phiên làm việc User & AI — Ngày 2026-11-21

## Chủ đề
Hoàn thiện toàn bộ 4 nhóm nhiệm vụ Machine Learning & Core System của Đức Huy (`plan.md` Mục 2A) và tích hợp quy trình làm việc chuẩn mực (`quy_tac_lam_viec.md`) cho nguyên mẫu nghiên cứu NCKH Wayfinder.

## Thành viên tham gia
- Người thực hiện: Đức Huy (AI Lead & ML Core) phối hợp cùng AI Assistant
- Phê duyệt: Nhóm NCKH Wayfinder

---

## Các Quyết định & Kết quả Thực hiện

### 1. Quản lý Nhánh Git & Môi trường Cục bộ
- Triển khai và làm việc hoàn toàn trên nhánh cục bộ `feature/ml-core-implementation` theo đúng quy ước `feature/ml-core-*` trong `plan.md` và `quy_tac_lam_viec.md`.
- Tuyệt đối không push lên remote GitHub hay thao tác trên nhánh `main`.
- Đảm bảo an toàn bảo mật: cập nhật `.gitignore` loại trừ model weights nặng (`*.pkl`, `*.pth`, `*.tflite`), file môi trường `.env`, cache Python và dữ liệu nhạy cảm. Duy trì file mẫu `.env.example` không chứa secret thật.

### 2. Nhóm 1: Thị giác & Định hướng trong nhà (`code/map_vision/`)
- Tích hợp và chạy thực tế mô hình nhận diện đồ vật MediaPipe ObjectDetector (`models/efficientdet_lite0.tflite`) trong `drift_detector.py`.
- Tích hợp `Depth-Anything-V2-Small` (Metric Depth Indoor) trong `depth_estimator.py` với cơ chế cắt vùng lõi 30–40% bounding box, tính trung vị và hiệu chuẩn khoảng cách Pinhole.
- Bổ sung bộ phát tín hiệu cảnh báo rung Haptic & âm thanh bíp tăng dần theo khoảng cách trong `haptic_alert.py` (`CRITICAL < 1.0m`, `WARNING 1.0–1.5m`, `SAFE >= 1.5m`).
- Hoàn thiện thuật toán định vị người đứng trong phòng từ $\ge 2$ mốc cố định bằng phương pháp Trilateration trong `localizer.py`.

### 3. Nhóm 2: Nhận diện Thuốc 3 lớp & Tiền Polymer VNĐ (`code/medicine_ocr/`, `code/vnd_currency/`)
- Tích hợp `PaddleOCR` (PP-OCRv6) đọc bao bì/đơn thuốc tiếng Việt, trích xuất tên thuốc, liều dùng hàng ngày và hạn sử dụng chuẩn xác trong `ocr_engine.py`.
- Huấn luyện và tích hợp mô hình Lớp 2 nhận diện ảnh hộp thuốc quen thuộc (`MobileLiteDW`) trong `medicine_checker.py`.
- Thiết lập cơ chế Fallback Lớp 3 gọi External Vision API (Gemini / OpenAI Compatible) qua cấu hình `.env` khi độ tin cậy local thấp, đồng thời che giấu secret key an toàn.
- Xây dựng mô hình CNN nhận diện 6 mệnh giá tiền polymer Việt Nam (10.000 – 500.000 VNĐ) kết hợp đối chiếu chữ số OCR và tính năng cộng tổng nhiều tờ tiền trong `code/vnd_currency/`.

### 4. Nhóm 3: Theo dõi Lối sống & Cảm biến Thời gian thực (`code/lifestyle_tracker/`, `code/api/`)
- Hoàn thiện bộ lọc nhiễu gia tốc điện thoại (EMA), đếm bước chân và phát hiện va đập té ngã 2 pha (va đập mạnh kèm bất động sau va đập) trong `step_counter.py`.
- Huấn luyện mô hình PyOD (`IForest` / `LOF`) trên bộ dữ liệu lối sống giả lập 30 ngày trong `activity_monitor.py` và `train_lifestyle_pyod.py` để phát hiện bất thường và giảm báo động giả.
- Hoàn thiện 2 kênh WebSocket thời gian thực trong `code/api/server.py`:
  - `/ws/sensors`: Nhận luồng cảm biến gia tốc và GPS trực tiếp từ điện thoại.
  - `/ws/camera`: Nhận luồng frame ảnh camera điện thoại, trả về phản hồi điều hướng trực tiếp `VISION_GUIDANCE` kết hợp MediaPipe, Depth-Anything-V2 và Haptic Proximity Alert.

### 5. Nhóm 4: Giọng nói & Smart SOS (`code/voice_io/`, `code/sos_engine/`)
- Tích hợp `faster-whisper` (`int8` CPU) nhận diện giọng nói tiếng Việt và bộ phân loại ý định (SOS Trigger, SOS Cancel, Navigation, Medicine Scan) trong `stt_engine.py`.
- Hoàn thiện luồng Smart SOS: đếm ngược xác minh 15–30s bằng giọng nói, hỏi thăm người dùng và tự động leo thang phát còi hú khẩn cấp kèm gửi cảnh báo HTTP/Push tới người giám hộ (`smart_sos.py`, `notifier.py`).

### 6. Nhóm 5: Đánh giá Thực nghiệm & Tổng hợp Chỉ số (`code/evaluation/`)
- Xây dựng gói đánh giá `code/evaluation/` (`run_benchmarks.py`) cung cấp hàm tính toán chỉ số chuẩn `compute_classification_metrics(y_true, y_pred)` an toàn với phép chia 0.
- Cung cấp hàm `run_all_benchmarks()` xuất báo cáo tổng hợp Precision, Recall, F1-Score và độ trễ trung bình của 4 phân hệ dưới định dạng JSON (`evaluation_summary.json`) và Markdown (`evaluation_summary.md`).

---

## Tiêu chí Nghiệm thu & Kiểm thử
- Toàn bộ unit test trong `code/` (`discover -s code -p "test_*.py" -v`) đều vượt qua 100%.
- Kiểm thử E2E liên phân hệ xác nhận luồng hoạt động ổn định từ camera/cảm biến điện thoại đến Dashboard người giám hộ.
- Đồng bộ toàn diện: Cập nhật `docs/CHANGELOG_CODE.md`, tích chọn các mục nhiệm vụ của Đức Huy trong `plan.md`, và chạy lệnh `tree /F /A > tree.txt`.
