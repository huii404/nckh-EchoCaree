# Nhật ký Thay đổi Code & Thư mục (Controlled Changelog)

## [2026-11-21] Tối ưu UI Tab gọn gàng, Responsive Mobile & Dynamic Data 100% từ JSON/JSONL
- `web_caregiver/index.html`, `styles.css`, `app.js`: Chuyển giao diện thành 4 Tab rõ ràng (*Tổng quan*, *Lối sống*, *Thuốc & Y tế*, *Nhật ký & Test*), responsive cho mobile, bỏ hardcode dữ liệu mẫu ở JS, đọc trực tiếp từ Backend JSON/JSONL (`/api/v1/caregiver/dashboard`, `/api/v1/logs/recent`).
- `code/api/server.py`: Thêm `default_caregiver_state()`, endpoint `POST /api/v1/demo/reset`, và lưu snapshot JSON cho mọi thao tác.

## [2026-11-21] Lưu Log WebSocket & Snapshot Trạng thái Demo (`event_logger.py`)
- Tạo `code/api/event_logger.py` (`L1–L58`): Ghi log JSONL theo ngày (`train_data/raw/lifestyle_logs/ws_events_YYYY-MM-DD.jsonl`) và lưu/khôi phục snapshot `caregiver_state_snapshot.json` khi tắt/bật lại server.
- `code/api/server.py`: Tích hợp `DemoEventLogger` vào `/ws/sensors`, tự khôi phục snapshot khi khởi động và thêm endpoint `GET /api/v1/logs/recent`.
- Mở rộng `code/test_skeleton.py` (10 unit tests) và cập nhật `tree.txt`.

## [2026-11-21] Bổ sung thư viện WebSocket vào `requirements.txt`
- `code/requirements.txt` (`L5–L7`): Đổi `uvicorn` thành `uvicorn[standard]` và thêm `websockets>=12.0` để hỗ trợ WebSocket `/ws/sensors`, `/ws/caregiver`.

## [2026-11-21] Liên thông Real-time `/ws/sensors` → `/ws/caregiver` & Trang Test Điện thoại
- `code/api/server.py` (`L111–L143`, `L271–L313`): Thêm `caregiver_ws_clients`, `/ws/caregiver` và `broadcast_dashboard_update()` để đẩy dữ liệu bước chân, GPS, thuốc, SOS real-time sang Dashboard ngay khi `/ws/sensors` hoặc REST API nhận sự kiện.
- `web_caregiver/app.js` (`L51–L90`): Kết nối WebSocket `/ws/caregiver` (tự động reconnect mỗi 3s) để cập nhật giao diện trực tiếp không cần bấm Refresh.
- Tạo `web_caregiver/phone_sensor.html`: Giao diện test trực tiếp trên điện thoại (đọc `DeviceMotionEvent` + `Geolocation` hoặc gửi mẫu test bước chân/té ngã). Cập nhật `tree.txt`.

## [2026-11-21] Hoàn thiện Luồng Cảm biến Điện thoại (`/ws/sensors`), Lọc nhiễu Bước chân & Mô phỏng
- Tạo `docs/04_giao_thuc_cam_bien_dien_thoai.md`: Chốt giao thức JSON (`timestamp, ax, ay, az`, optional `lat, lng`, đơn vị chuẩn `m/s²`), quy tắc kiểm tra và 3 sự kiện phản hồi (`STEP_UPDATE`, `SOS_VERIFY`, `INVALID_PAYLOAD`).
- `code/lifestyle_tracker/step_counter.py` (`L1–L179`): Thêm `validate_sensor_payload()` (chặn NaN/Inf/bool/GPS lỗi), lọc nhiễu EMA, khoảng trễ tối thiểu 0.30s, và phát hiện nghi té ngã 2 pha (va đập + bất động ngắn sau va đập).
- `code/api/server.py` (`L111–L151`, `L243–L266`): Tách hàm `process_sensor_message()`, bắt lỗi JSON không làm sập WebSocket `/ws/sensors`, cập nhật GPS & quãng đường lên Dashboard.
- Tạo `code/lifestyle_tracker/simulate_phone_sensors.py` & mở rộng `code/test_skeleton.py` (9 unit tests). Cập nhật `tree.txt`.

## [2026-11-21] Rà soát & Sửa các lỗi logic quan trọng theo Review (SOS, Hạn thuốc, Dashboard, Scope Demo)
- `code/sos_engine/smart_sos.py` (`L1–L94`) & `code/main_pipeline.py` (`L95–L117`): Quản lý thời điểm bắt đầu và `remaining_sec` ở backend; chặn tự động leo thang khi chưa hết hạn (`force=False`); `handle_fall_or_sos()` chỉ bắt đầu xác minh thay vì leo thang ngay.
- `code/medicine_ocr/medicine_checker.py` (`L1–L148`) & `code/medicine_ocr/ocr_engine.py` (`L1–L64`): Phân tích hạn dùng đầy đủ ngày/tháng/năm (`parse_expiry_date`); trả `NEEDS_VERIFICATION` thay vì `SAFE` khi thiếu hạn dùng hoặc OCR độ tin cậy thấp; siết chặt regex ngày tháng.
- `code/lifestyle_tracker/activity_monitor.py` (`L1–L113`): Xử lý lệch giờ thức dậy qua nửa đêm, tách mức `REMINDER` vs `NEEDS_CHECK`, thêm `pyod_status="not_loaded"` khi chưa nạp model.
- `code/lifestyle_tracker/step_counter.py` (`L1–L77`): Thêm khoảng trễ tối thiểu `min_step_interval_sec=0.30` và hỗ trợ đơn vị `g`/`m/s2`.
- `code/map_vision/localizer.py` (`L1–L63`): Ghi rõ phương pháp trung bình vector (demo) và đo độ phân tán `spread_m`.
- `code/api/server.py` (`L1–L240`), `web_caregiver/index.html`, `web_caregiver/app.js`: Giới hạn CORS cho `localhost`/`127.0.0.1`, bỏ GPS giả mặc định, đồng bộ `remaining_sec` từ backend, hiển thị rõ trạng thái mất kết nối/mô phỏng local (không báo giả đã gửi thành công).
- Tạo `code/test_skeleton.py` (`L1–L102`) và cập nhật `README.md` (ghi rõ trạng thái Prototype/Demo & bảng tính năng) + `tree.txt`.

## [2026-11-21] Cập nhật phân công nhóm trong `plan.md`
- `plan.md` (`L1–L90`): Điều chỉnh đúng vai trò 3 thành viên: **Đức Huy** (code khó / AI-ML & WebSocket Core), **Huyphan** (code dễ: `web_caregiver/` UI, `configs/`, script sinh CSV & regex đơn giản), và **Tuấn Anh** (No code — research tài liệu trên mạng, tổng hợp tính năng/phong cách & viết báo cáo `.docx`).

## [2026-11-21] Lập kế hoạch phân công nhóm 3 thành viên (`plan.md`)
- Tạo `plan.md` (`L1–L84`): Phân công chi tiết cho **Huy** (ML & Core), **Tuấn Anh** (Tổng hợp nghiệp vụ thuốc/giọng nói, dữ liệu train & code nhẹ), và **Huyphan** (UI Web Người giám hộ `web_caregiver/`, tài liệu NCKH & kiểm thử), kèm lộ trình 3 tuần và quy tắc tránh xung đột Git.
- Cập nhật `tree.txt`.

## [2026-11-21] Xây dựng Giao diện Web Thống kê Người Giám Hộ (`web_caregiver/`)

### 1. Thêm mới thư mục `web_caregiver/`
- Tạo `web_caregiver/index.html` (`L1–L147`): Giao diện Dashboard Người Giám Hộ gồm 4 thẻ KPI, banner đếm ngược Smart SOS (20s), biểu đồ vận động 7 ngày, quản lý thuốc 2 chiều, Hồ sơ y tế số + GPS, nhật ký cảnh báo và bộ giả lập tín hiệu từ thiết bị người bệnh.
- Tạo `web_caregiver/styles.css` (`L1–L270`): Giao diện responsive, tương phản cao.
- Tạo `web_caregiver/app.js` (`L1–L373`): Kết nối `FastAPI` (`/api/v1/caregiver/dashboard`, `/api/v1/lifestyle/log`, `/api/v1/medicine/scan`, `/api/v1/sos/*`) và tự động chuyển sang chế độ Demo Local khi chưa bật backend.

### 2. Cập nhật `code/api/server.py` & `tree.txt`
- `code/api/server.py` (`L1–L218`): Bổ sung dữ liệu khởi tạo mẫu 7 ngày, endpoint `/api/v1/medicine/remind`, `/api/v1/sos/escalate`, cấu hình CORS và mount `web_caregiver/` tại `/`.
- Cập nhật `tree.txt` theo quy tắc.

## [2026-11-21] Xây dựng Khung sườn Logic 6 Repo Core, API WebSocket & Tài liệu Train Data (`feature/core-skeleton-and-data-guide`)

### 1. Thêm mới thư mục & file khung sườn Python Core (theo 6 repo Core & câu hỏi phản biện trong `note.txt`)
- Tạo `code/api/__init__.py` & `code/api/server.py` (`L1–L148`): Khung sườn Backend `FastAPI` REST + WebSocket (`/ws/sensors` nhận gia tốc/GPS từ điện thoại, `/ws/camera` nhận khung hình HD, `/api/v1/caregiver/dashboard` cho UI người giám hộ).
- Tạo `code/map_vision/__init__.py`, `code/map_vision/depth_estimator.py` (`L1–L60`, adapter `Depth-Anything-V2`), và `code/map_vision/localizer.py` (`L1–L70`, định vị tương đối trong nhà bằng mốc cố định).
- Tạo `code/medicine_ocr/__init__.py`, `code/medicine_ocr/ocr_engine.py` (`L1–L62`, adapter `PaddleOCR`), và `code/medicine_ocr/medicine_checker.py` (`L1–L118`, kiến trúc Hybrid 3 lớp: OCR + ML bao bì + External Vision API fallback).
- Tạo `code/lifestyle_tracker/__init__.py` và `code/lifestyle_tracker/step_counter.py` (`L1–L56`, đếm bước chân, đo km & phát hiện va đập té ngã từ luồng cảm biến điện thoại).
- Tạo `code/voice_io/__init__.py`, `code/voice_io/stt_engine.py` (`L1–L39`, adapter `faster-whisper` & phân loại ý định SOS), và `code/voice_io/tts_engine.py` (`L1–L20`).
- Tạo `code/sos_engine/__init__.py` và `code/sos_engine/smart_sos.py` (`L1–L69`, đếm ngược xác minh 15–30s & leo thang đa tầng).
- Tạo `configs/indoor_map_sample.json` (`L1–L16`): Bản đồ mẫu chuẩn (mốc cố định & vật thể di động) thay cho đường dẫn thiếu trước đó.

### 2. Cập nhật các file khung hiện có
- `code/map_vision/drift_detector.py` (`L1–L69`): Nâng cấp thành class `MapDriftDetector` theo chuẩn `MediaPipe` và giữ hàm tương thích ngược `check_map_drift`.
- `code/lifestyle_tracker/activity_monitor.py` (`L1–L94`): Bổ sung khung tích hợp `PyOD` (`IForest`), kiểm tra lệch giờ thức dậy, lọc trạng thái cắm sạc điện thoại và tỷ lệ tuân thủ uống thuốc.
- `code/sos_engine/notifier.py` (`L1–L37`): Bổ sung `send_sos_escalation` hỗ trợ gửi GPS, Hồ sơ y tế số và danh sách liên hệ ưu tiên.
- `code/main_pipeline.py` (`L1–L122`): Kết nối đầy đủ 5 phân hệ khung sườn và trỏ bản đồ mẫu sang `configs/indoor_map_sample.json`.

### 3. Thêm tài liệu Train Data, Sơ đồ UI & Đồng bộ tài liệu
- Tạo `docs/03_du_lieu_va_nguon_train_data.md`: Bảng chi tiết train data cho từng tính năng và nguồn dataset uy tín (COCO, Open Images, NYU Depth V2, SUN RGB-D, VAIPE, OpenFDA, UCI HAR, WISDM, SisFall, Common Voice, VIVOS) kèm giấy phép.
- Tạo `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`: Sơ đồ Mermaid kết nối điện thoại qua WebSocket và giao diện Dashboard Người giám hộ.
- Tạo `docs/chat_logs/2026-11-21_khung_suon_logic_va_train_data.md`: Minh chứng trao đổi User–AI.
- Cập nhật đồng bộ: `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `train_data/README.md`, `docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md` (sửa link tương đối `./readmes/`), và `tree.txt`.

---

## [2026-11-20] Chuyển hướng sang Theo dõi Lối sống (Web–App) & Dọn dẹp định hướng cũ

### 1. Xóa thư mục / file không còn phù hợp (Khám sức khỏe bên trong: tiếng ho, nhịp tim, huyết áp, smartwatch)
- Xóa `code/audio_health/` (chứa `feature_librosa.py`).
- Xóa `code/smartwatch_vitals/`.
- Xóa `train_data/raw/cough_audio/`, `train_data/raw/normal_audio/`, `train_data/raw/voice_tone/`, `train_data/processed/spectrograms/`, `train_data/scripts/preprocess_audio.py`.
- Xóa 7 file tài liệu cũ bị mâu thuẫn trong `docs/` (`01_` → `07_`) và 3 README không còn dùng (`librosa`, `speechbrain`, `bleak`).

### 2. Thêm mới thư mục / file theo định hướng Lối sống & Quản trị dự án
- Tạo `quy_tac_lam_viec.md` và `.gitignore`.
- Tạo `code/lifestyle_tracker/activity_monitor.py` (`L1–L60`): theo dõi số km đi/ngày, khung giờ thức dậy/ngủ và phát hiện bất thường lối sống.
- Tạo `docs/chat_logs/` (lưu minh chứng trao đổi User–AI).
- Tạo `train_data/raw/lifestyle_logs/` và `train_data/processed/lifestyle_features/`.
- Tải thêm README gốc của `fastapi/fastapi` (MIT) và `yzhao062/pyod` (BSD-2-Clause) vào `docs/repo_reviews/readmes/`.

### 3. Cập nhật đồng bộ các file hiện có
- `configs/medical_profile_sample.json` (`L14–L21`): đổi `vitals_thresholds` (nhịp tim/huyết áp) thành `lifestyle_baseline` (giờ thức dậy/ngủ, mục tiêu km/ngày, thời gian bất động).
- `code/main_pipeline.py` (`L1–L70`): loại bỏ luồng `audio_health`, thay bằng luồng `LifestyleMonitor` + `check_map_drift` + `CaregiverNotifier`.
- `code/requirements.txt` (`L1–L10`): bỏ `librosa`, `soundfile`, thêm `fastapi`, `uvicorn`, `pyod`, `scikit-learn`, `pandas`, `faster-whisper`, `paddleocr`.
- Cập nhật đồng bộ: `README.md`, `y_tuong_vide_coding.docx`, `y_tuong_vide_coding_chi_tiet.md`, 4 sơ đồ Mermaid trong `docs/diagrams/`, `docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md`, và `tree.txt`.
