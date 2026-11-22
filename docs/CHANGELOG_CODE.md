# Nhật ký Thay đổi Code & Thư mục (Controlled Changelog)

> Quy chuẩn ghi log theo `quy_tac_lam_viec.md`: `**[Tên người làm] | YYYY-MM-DD HH:MM:** Nội dung thay đổi (File / dòng / lý do).`

## Ngày 2026-11-21 (`feature/ml-core-implementation`)
- **[Đức Huy / AI] | 2026-11-21 08:40:** Cập nhật đồng bộ `README.md` (Mục 1 & lời mở đầu): sửa thông tin cũ lỗi thời ("chưa nạp model / stub / chưa có data tiền") thành trạng thái thực tế chính xác: toàn bộ 5 phân hệ ML Core, 4 mô hình Machine Learning thực tế (`*.pth`, `*.tflite`, `*.pkl`) đã được nạp và huấn luyện hoàn chỉnh, vượt qua 64/64 bài kiểm thử.
- **[Đức Huy / AI] | 2026-11-21 08:15:** Tích hợp bộ dữ liệu dược phẩm VAIPE (VinUni-Illinois Smart Health Center & VinIF) & Nâng cấp toàn diện bộ tạo ảnh vỉ/hộp thuốc Việt Nam:
  - Tiếp thu phản biện của người dùng về việc dữ liệu cũ có hình dạng hình học 100% giống nhau và chưa sát mẫu mã bao bì thuốc tại Việt Nam.
  - Xây dựng mô-đun tích hợp & ánh xạ chuẩn 108 lớp dược phẩm VAIPE: `code/medicine_ocr/vaipe_dataset.py` và script tự động đồng bộ metadata/nhãn/ảnh mẫu `train_data/scripts/download_vaipe_dataset.py`.
  - Thiết kế lại bộ sinh ảnh bao bì thực tế đa dạng 5 kiểu hình thái dược phẩm Việt Nam: Vỉ nhôm Alu-Alu (dập nổi hốc viên, gân ép caro chống ẩm mép vỉ), Vỉ bấm nhựa PVC trong suốt (thấy rõ viên nang 2 màu đỏ-vàng hoặc viên nén dài vạch bẻ đôi), Mặt sau màng nhôm in chữ dọc/ngang, Hộp thuốc chuẩn Bộ Y Tế (dải màu hãng DHG/Imexpharm/Stada/Hataphar, logo Rx, SĐK, cảnh báo an toàn), và Mặt nắp hông hộp có mã vạch EAN-13.
  - Huấn luyện lại mô hình Lớp 2 `models/medicine_box_classifier.pth` đạt **100% Accuracy & 1.0 Macro F1** trên tập test giữ lại (độ trễ siêu tốc ~3.27ms).
  - Cập nhật tài liệu `docs/03_du_lieu_va_nguon_train_data.md`, toàn bộ 64/64 bài kiểm thử (`test_*.py`) chạy vượt qua 100%.
- **[Đức Huy / AI] | 2026-11-21 06:15:** Hoàn tất toàn bộ 4 phân hệ ML & Core theo `plan.md` (Mục 2A):
  - Phân hệ 1 (`map_vision`): Tích hợp MediaPipe ObjectDetector (`drift_detector.py`), Depth-Anything-V2 Small metric depth với Pinhole calibration (`depth_estimator.py`), cảnh báo rung Haptic & bíp tăng dần (`haptic_alert.py`), và định vị Trilateration đa mốc (`localizer.py`).
  - Phân hệ 2 (`medicine_ocr` & `vnd_currency`): Tích hợp PaddleOCR PP-OCRv6, bộ phân loại hộp thuốc Lớp 2 MobileLiteDW, Fallback Lớp 3 External Vision API qua `.env` (`medicine_checker.py`), và mô hình MobileNet nhận diện 6 mệnh giá polymer VNĐ kèm kiểm chứng chữ số OCR (`vnd_currency/`).
  - Phân hệ 3 (`lifestyle_tracker` & `api`): Bộ lọc EMA đếm bước & phát hiện ngã 2 pha (`step_counter.py`), mô hình PyOD IForest/LOF trên dữ liệu 30 ngày (`activity_monitor.py`), WebSocket `/ws/sensors` và `/ws/camera` stream live `VISION_GUIDANCE` (`code/api/server.py`).
  - Phân hệ 4 (`voice_io` & `sos_engine`): faster-whisper int8 CPU STT tiếng Việt, phân loại ý định, đếm ngược xác minh SOS 15–30s và cảnh báo HTTP/Push (`smart_sos.py`, `notifier.py`).
  - Phân hệ 5 (`evaluation`): Xây dựng mô-đun `code/evaluation/` (`run_benchmarks.py`) và test `code/test_evaluation.py` tính toán Precision, Recall, F1-Score, độ trễ và xuất báo cáo markdown/json.
  - Đồng bộ quy trình: Tích chọn checkbox `plan.md`, tạo biên bản `docs/chat_logs/2026-11-21_hoan_thien_ml_core_va_quy_trinh_duc_huy.md`, và chạy lại `tree /F /A > tree.txt`.
- **[Đức Huy / AI] | 2026-11-21 05:16:** Khởi tạo nền tảng M1 (`m1_env_git_foundation`): tạo nhánh `feature/ml-core-implementation`, cập nhật `.gitignore` (bỏ qua `*.pkl`, `*.joblib`, `*.h5`, `*.keras`, `*.safetensors`, `*.bin`, `.cache/`, `.pytest_cache/`, `build/`, `dist/`), tạo `.env.example` (`L1–L33`, không chứa secret thật) và `models/.gitkeep`, cập nhật `code/requirements.txt` (`L1–L33`, chốt 25 gói tương thích Python 3.11 CPU), bổ sung mục 3 kiểm tra giấy phép mã nguồn mở vào `docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md`, và đồng bộ `tree.txt`.

## Ngày 2026-11-21 (`feature/core-skeleton-and-data-guide`)
- **[Đức Huy / AI] | 2026-11-21 04:33:** Làm sạch & đồng bộ dữ liệu theo kiểm duyệt (mục 1, 3, 4, 5, 6): sửa `4 → 5 phân hệ` trong `y_tuong_vide_coding_chi_tiet.md` (`L19`) và `plan.md` (`L89, L108`); bổ sung Cảnh báo Rung & Tiền VNĐ vào `docs/diagrams/01_`, `03_`, `04_`; giao Tuấn Anh đồng bộ `y_tuong_vide_coding.docx`; chuyển `note.txt` vào `docs/chat_logs/2026-11-21_hoi_dap_ky_thuat_note.md`; cập nhật `docs/02_uoc_luong_khoang_cach_camera.md` (`L25`); chuẩn hóa định dạng `CHANGELOG_CODE.md` và cập nhật `tree.txt`.
- **[Đức Huy / AI] | 2026-11-21 04:29:** Cập nhật `quy_tac_lam_viec.md` (`L16–L22`) chốt quy chuẩn ghi log kèm `[Tên người làm] | YYYY-MM-DD HH:MM`.
- **[Đức Huy / AI] | 2026-11-21 04:21:** Ghi nhận đổi tên dự án (trùng `Wayfindr`), bổ sung Cảnh báo rung Haptic và Nhận diện Tiền VNĐ vào `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `docs/03_du_lieu_va_nguon_train_data.md`, `plan.md`, và `docs/chat_logs/2026-11-21_cap_nhat_ten_va_tinh_nang_moi.md`.
- **[Đức Huy / AI] | 2026-11-21 04:02:** Tối ưu UI Web Người giám hộ thành 4 Tab gọn gàng, Responsive Mobile và 100% Dynamic Data đọc từ JSON/JSONL (`web_caregiver/index.html`, `styles.css`, `app.js`, `code/api/server.py` thêm `POST /api/v1/demo/reset`).
- **[Đức Huy / AI] | 2026-11-21 03:49:** Tạo `code/api/event_logger.py` (`L1–L58`) lưu log WebSocket dạng JSONL theo ngày & snapshot khôi phục trạng thái; thêm `GET /api/v1/logs/recent` và test `TestDemoEventLogger` trong `code/test_skeleton.py`.
- **[Đức Huy / AI] | 2026-11-21 03:46:** Cập nhật `code/requirements.txt` (`L5–L7`) đổi sang `uvicorn[standard]` và thêm `websockets>=12.0`.
- **[Đức Huy / AI] | 2026-11-21 03:39:** Liên thông real-time `/ws/sensors` $\rightarrow$ `/ws/caregiver` trong `code/api/server.py` & `web_caregiver/app.js`; tạo trang test điện thoại `web_caregiver/phone_sensor.html`.
- **[Đức Huy / AI] | 2026-11-21 03:36:** Hoàn thiện giao thức cảm biến điện thoại (`docs/04_giao_thuc_cam_bien_dien_thoai.md`), `validate_sensor_payload()` + lọc nhiễu EMA + phát hiện té ngã 2 pha (`code/lifestyle_tracker/step_counter.py`), và script giả lập `simulate_phone_sensors.py`.
- **[Đức Huy / AI] | 2026-11-21 03:28:** Sửa các lỗi logic quan trọng theo review: đếm ngược SOS thật ở backend (`smart_sos.py`, `main_pipeline.py`), kiểm tra hạn thuốc đầy đủ ngày/tháng/năm & `NEEDS_VERIFICATION` (`medicine_checker.py`, `ocr_engine.py`), giới hạn CORS local (`server.py`), thu hẹp mô tả đúng bản Demo trong `README.md`, và tạo bộ unit test `code/test_skeleton.py`.
- **[Đức Huy / AI] | 2026-11-21 03:18:** Lập & cập nhật kế hoạch phân công nhóm 3 thành viên dạng checkbox (`plan.md`: Đức Huy, Huyphan, Tuấn Anh).
- **[Đức Huy / AI] | 2026-11-21 03:07:** Xây dựng giao diện Web Dashboard Người giám hộ (`web_caregiver/`) và mount vào `code/api/server.py`.
- **[Đức Huy / AI] | 2026-11-21 01:03:** Xây dựng bộ khung sườn logic 6 repo Core (`code/api/`, `map_vision/`, `medicine_ocr/`, `lifestyle_tracker/`, `voice_io/`, `sos_engine/`, `configs/indoor_map_sample.json`), tài liệu nguồn Train Data uy tín (`docs/03_du_lieu_va_nguon_train_data.md`), sơ đồ UI (`docs/diagrams/05_...`), và biên bản `docs/chat_logs/2026-11-21_khung_suon_logic_va_train_data.md`.

---

## Ngày 2026-11-20 (Chuyển hướng sang Theo dõi Lối sống Web–App)
- **[Đức Huy / AI] | 2026-11-20 21:28:** Xóa các phân hệ không phù hợp (nhịp tim, huyết áp, tiếng ho, smartwatch: `code/audio_health/`, `code/smartwatch_vitals/`, 7 file `docs/` cũ); tạo `quy_tac_lam_viec.md`, `.gitignore`, `code/lifestyle_tracker/activity_monitor.py`, `docs/chat_logs/2026-11-20_chuyen_huong_loi_song.md`; chốt 6 repo GitHub Core và đồng bộ toàn bộ tài liệu + `tree.txt`.
