# Rà soát & Review các Repository GitHub Core (Định hướng Web – App – Lifestyle)

Toàn bộ danh sách dưới đây đã được kiểm chứng qua GitHub API và tải `README.md` gốc tại [readmes/](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes) (chưa clone code).

## 1. Các Repo đã LOẠI BỎ (Do đổi định hướng bỏ khám bên trong hoặc không đạt chuẩn)

| Repo cũ | Lý do loại bỏ |
| :--- | :--- |
| `SCIA-Premium/CoughClassifier`, `wadhwaniai/cough-against-covid`, `anu-shrivastava/DL-based-Cough-Sneeze-Detector` | Đã bỏ phân hệ nhận diện tiếng ho (không đủ dữ liệu y tế chuẩn); các repo này cũng yếu (0–6 stars) hoặc đã Archived. |
| `librosa/librosa`, `speechbrain/speechbrain` | Không còn cần phân tích âm học y tế chuyên sâu (ho, khàn tiếng, nói ngọng). |
| `hbldh/bleak` | Đã bỏ kết nối đồng hồ đo nhịp tim/huyết áp (không đủ thiết bị vật lý chuyên dụng). |
| `rhasspy/piper` / `OHF-Voice/piper1-gpl` | Bản MIT cũ đã Archived (08/2025); bản mới đổi sang GPL-3.0 (copyleft). |
| `isl-org/MiDaS`, `ultralytics/ultralytics` | MiDaS đã Archived (2024); Ultralytics dính giấy phép AGPL-3.0. |

## 2. Danh sách 6 Repo CORE ĐẠT CHUẨN (Active + Permissive License)

| STT | Repository | Stars | Giấy phép | Cập nhật | Vai trò làm nền/bàn đạp trong dự án | README gốc |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | **`fastapi/fastapi`** | 104,972 | **MIT** | 2026-11-18 | **Backend Web/App Core:** Xây dựng API kết nối giữa Web/Mobile App và các module Python ML (nhật ký thuốc, biểu đồ lối sống, Smart SOS). | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/fastapi_fastapi_README.md) |
| 2 | **`yzhao062/pyod`** | 10,097 | **BSD-2-Clause** | 2026-11-12 | **Phân tích Bất thường Lối sống (Lifestyle Anomaly Detection):** Phát hiện lệch khung giờ thức dậy/ngủ, số km đi/ngày giảm đột ngột hoặc bất động bất thường. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/yzhao062_pyod_README.md) |
| 3 | **`SYSTRAN/faster-whisper`** | 26,877 | **MIT** | 2026-11-12 | **Giọng nói (STT) & Từ khóa SOS:** Nhanh gấp 4x `openai/whisper`, hỗ trợ `int8` CPU, đóng gói sẵn PyAV không cần FFmpeg rời. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/SYSTRAN_faster-whisper_README.md) |
| 4 | **`PaddlePaddle/PaddleOCR`** | 92,927 | **Apache-2.0** | 2026-09-16 | **Quản lý thuốc (OCR):** Nhẹ, hỗ trợ 100+ ngôn ngữ (có tiếng Việt), đọc tên thuốc, liều dùng, hạn sử dụng từ ảnh hộp/đơn thuốc. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/PaddlePaddle_PaddleOCR_README.md) |
| 5 | **`DepthAnything/Depth-Anything-V2`** | 9,179 | **Apache-2.0** | 2026-03-24 | **Đo khoảng cách (mét):** Có bản Small (24.8M params) và nhánh **Metric Depth Indoor** để đọc khoảng cách mét tới đồ vật. | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/DepthAnything_Depth-Anything-V2_README.md) |
| 6 | **`google-ai-edge/mediapipe`** | 37,747 | **Apache-2.0** | 2026-11-19 | **Nhận diện đồ vật & Bản đồ:** Chạy thời gian thực đa nền tảng, thay thế an toàn cho `ultralytics` (AGPL-3.0). | [README](file:///g:/Code/even%20vide%20coding/docs/repo_reviews/readmes/google-ai-edge_mediapipe_README.md) |
