# Biên bản Trao đổi User & AI — Ngày 2026-11-21

## Chủ đề
Phản biện 9 câu hỏi kỹ thuật trong `note.txt`, xây dựng bộ khung sườn logic đầy đủ cho 6 repo Core (kèm mở rộng API WebSocket, định vị mốc cố định, Hybrid Medicine OCR+ML+API, đếm bước cảm biến điện thoại) và lập tài liệu nguồn Train Data uy tín.

## Quyết định chính
1. **Tạo nhánh tính năng `feature/core-skeleton-and-data-guide`** theo đúng `quy_tac_lam_viec.md` (không làm trực tiếp trên `main`).
2. **Mở rộng khung sườn code trong `code/`:**
   - Thêm thư mục `code/api/` (`server.py` dùng `FastAPI` + WebSocket `/ws/sensors`, `/ws/camera`, Dashboard Người giám hộ).
   - Hoàn thiện khung sườn adapter cho `map_vision/` (`MediaPipe`, `Depth-Anything-V2`, `IndoorLandmarkLocalizer`), `medicine_ocr/` (Hybrid 3 lớp `PaddleOCR` + ML bao bì + External Vision API), `lifestyle_tracker/` (`PyOD` + `PhoneSensorStepCounter`), `voice_io/` (`faster-whisper` + TTS), và `sos_engine/` (`SmartSOSEngine`).
   - Thêm bản đồ mẫu `configs/indoor_map_sample.json` tuân thủ `.gitignore`.
3. **Chuẩn hóa tài liệu Train Data & Nguồn uy tín (`docs/03_du_lieu_va_nguon_train_data.md`):**
   - Liệt kê rõ dữ liệu và nguồn uy tín kèm giấy phép (COCO, Open Images, NYU Depth V2, SUN RGB-D, VAIPE, OpenFDA, UCI HAR, WISDM, SisFall, Common Voice Vietnamese, VIVOS).
   - Quy định cài thư viện core qua `pip` hoặc clone vào `external/` (không nhúng trực tiếp `.git` con vào repo).
4. **Đồng bộ tài liệu & sơ đồ:** Thêm `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`, cập nhật `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `train_data/README.md`, `REVIEW_TONG_HOP_CORE_REPOS.md`, `CHANGELOG_CODE.md` và chạy lại `tree /F /A > tree.txt`.
