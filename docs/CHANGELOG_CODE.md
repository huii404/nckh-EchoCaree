# Nhật ký Thay đổi Code & Thư mục (Controlled Changelog)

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
