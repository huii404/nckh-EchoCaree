# Nhật ký Thay đổi Code & Thư mục (Controlled Changelog)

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
