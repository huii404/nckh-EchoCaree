# Rà soát & Review các Repository GitHub Core (Đã đọc README gốc, chưa clone)

Toàn bộ dữ liệu dưới đây được kiểm tra trực tiếp từ GitHub API và tải `README.md` gốc về thư mục [readmes/](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes) để đánh giá trước khi quyết định dùng làm core.

## 1. Các Repo CŨ đã LOẠI BỎ / THAY THẾ sau khi rà soát

| Repo cũ | Lý do loại bỏ (Kiểm chứng thực tế) | Giải pháp thay thế |
| :--- | :--- | :--- |
| `SCIA-Premium/CoughClassifier` | **0 stars**, chỉ đạt ~70% độ chính xác phân biệt ho COVID/thường, không đủ chuẩn làm core. | `speechbrain/speechbrain` + `librosa/librosa` |
| `wadhwaniai/cough-against-covid` | **Archived (2022)**, 36 stars, không còn duy trì. | Chỉ tham khảo học thuật, không đưa vào core |
| `anu-shrivastava/DL-based-Cough-Sneeze-Detector` | **6 stars**, dự án cá nhân từ 2022. | Tự huấn luyện CNN/GRU trên `librosa` + `speechbrain` |
| `rhasspy/piper` | **Archived (26/08/2025)**. Bản kế nhiệm `OHF-Voice/piper1-gpl` đổi sang **GPL-3.0** (copyleft, bất lợi nếu đóng gói thương mại). | MVP dùng `edge-tts` (tiếng Việt tốt) hoặc cân nhắc `hexgrad/kokoro` (Apache-2.0) / bản MIT cũ của Piper cho offline |
| `isl-org/MiDaS` | **Archived (2024)**. | `DepthAnything/Depth-Anything-V2` (Apache-2.0, active, có **Metric Depth** đo thẳng ra mét) |
| `ultralytics/ultralytics` | Giấy phép **AGPL-3.0** (bắt buộc mở toàn bộ source hoặc mua license thương mại). | `google-ai-edge/mediapipe` (Apache-2.0) |

## 2. Danh sách 7 Repo CORE ĐẠT CHUẨN (Active + Permissive License)

| STT | Repository | Stars | Giấy phép | Cập nhật gần nhất | Vai trò trong dự án | File README đã tải |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | **`SYSTRAN/faster-whisper`** | 26,877 | **MIT** | 2026-11-12 | **STT (Giọng nói → Văn bản) & Từ khóa SOS:** Nhanh gấp 4 lần `openai/whisper`, hỗ trợ lượng tử hóa `int8` trên CPU, không cần cài FFmpeg rời (đóng gói sẵn PyAV). | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/SYSTRAN_faster-whisper_README.md) |
| 2 | **`PaddlePaddle/PaddleOCR`** | 92,927 | **Apache-2.0** | 2026-09-16 | **Quản lý thuốc (OCR):** Nhẹ, hỗ trợ 100+ ngôn ngữ (có tiếng Việt), đọc tên thuốc, liều dùng, hạn sử dụng từ ảnh hộp/đơn thuốc. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/PaddlePaddle_PaddleOCR_README.md) |
| 3 | **`DepthAnything/Depth-Anything-V2`** | 9,179 | **Apache-2.0** | 2026-03-24 | **Đo khoảng cách (mét):** Ước lượng độ sâu từ 1 camera đơn, có bản **Small (24.8M params)** và **Metric Depth** để tính đồ vật cách bao nhiêu mét. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/DepthAnything_Depth-Anything-V2_README.md) |
| 4 | **`google-ai-edge/mediapipe`** | 37,747 | **Apache-2.0** | 2026-11-19 | **Nhận diện đồ vật & Bản đồ:** Chạy thời gian thực trên CPU/mobile, không vướng AGPL-3.0. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/google-ai-edge_mediapipe_README.md) |
| 5 | **`librosa/librosa`** | 9,040 | **ISC (≈ MIT)** | 2026-11-19 | **Audio DSP:** Trích xuất Mel-Spectrogram, MFCC, cao độ/độ rung thanh quản (phát hiện khàn tiếng, hụt hơi, tiếng ho). | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/librosa_librosa_README.md) |
| 6 | **`speechbrain/speechbrain`** | 11,944 | **Apache-2.0** | 2026-10-14 | **Phân tích sắc thái giọng & âm thanh y tế:** Toolkit PyTorch chuẩn để nhận diện nói ngọng, hụt hơi, khàn tiếng và phân loại âm thanh hô hấp. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/speechbrain_speechbrain_README.md) |
| 7 | **`hbldh/bleak`** | 2,579 | **MIT** | 2026-11-07 | **Kết nối Đồng hồ thông minh (BLE):** Thư viện Python `asyncio` cross-platform (Windows/Linux/macOS/Android) đọc GATT dịch vụ nhịp tim, huyết áp, cảm biến từ đồng hồ. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/hbldh_bleak_README.md) |
