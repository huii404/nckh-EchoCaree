# TÀI LIỆU KỸ THUẬT CHI TIẾT (ĐÃ RÀ SOÁT CORE REPO): HỆ THỐNG HỖ TRỢ NGƯỜI KHIẾM THỊ & Y TẾ

## 1. Phạm vi Hệ thống & Kiến trúc Python ML Core

Hệ thống phục vụ người khiếm thị sống độc lập và người thân/người giám hộ theo dõi từ xa thông qua nền tảng **Web**, **Mobile App**, **Đồng hồ thông minh (Smartwatch BLE)** và lõi **Python Machine Learning** (kiến trúc Hybrid AI: ưu tiên xử lý cục bộ để đạt độ trễ thấp và hoạt động offline, kết hợp External AI API cho ngữ cảnh phức tạp).

> Xem sơ đồ kiến trúc & luồng hoạt động (Mermaid) tại:
> - [Sơ đồ Kiến trúc Tổng thể](./docs/diagrams/01_kien_truc_tong_the.md)
> - [Sơ đồ Luồng Smart SOS (15–30s)](./docs/diagrams/02_smart_sos_sequence.md)
> - [Sơ đồ Ước lượng Khoảng cách (Mét)](./docs/diagrams/03_distance_estimation_flow.md)
> - [Sơ đồ Quy trình Train Data](./docs/diagrams/04_training_pipeline.md)

## 2. Đặc tả 5 Phân hệ Chức năng Cốt lõi

| Phân hệ | Đầu vào (Input) | Logic xử lý & Đầu ra (Output) |
| :--- | :--- | :--- |
| **1. Định hướng & Đo khoảng cách (mét)** | Giọng nói + Camera + Sơ đồ nhà (Ảnh/JSON) | `MediaPipe` nhận diện đồ vật + `Depth-Anything-V2-Small` (Metric Indoor) đo khoảng cách theo mét (lấy trung vị vùng lõi 30–40% bbox) + hiệu chuẩn Pinhole nếu có vật mốc chuẩn → Đọc to hướng & số mét. |
| **2. Quản lý & Nhận diện thuốc** | Camera chụp hộp/đơn thuốc + Lịch uống thuốc | `PaddleOCR` (Apache-2.0) nhận diện tiếng Việt/Anh: tên thuốc, liều dùng, hạn sử dụng; nhắc uống thuốc 2 chiều & đồng bộ nhật ký cho người thân. |
| **3. Theo dõi sinh tồn & Sắc thái giọng** | Smartwatch BLE (nhịp tim, huyết áp) + Micro nền | `Bleak` đọc cảm biến liên tục, cảnh báo sớm khi tụt huyết áp/nhịp tim cao; `Librosa` + `SpeechBrain` phân tích khàn tiếng, hụt hơi, nói ngọng, tiếng ho. |
| **4. Smart SOS Đa tầng & Hồ sơ y tế số** | Té ngã / Chỉ số nguy hiểm / Từ khóa khẩn cấp | Xác minh **15–30 giây** lọc báo động giả. Nếu không phản hồi: phát còi + đọc to Hồ sơ y tế số tại chỗ, đồng thời leo thang gửi GPS + chỉ số sinh tồn + Hồ sơ y tế số theo thứ tự ưu tiên tới nhiều người thân. |
| **5. Quản trị & Cấu hình (`configs/`)** | Hồ sơ y tế số & Ngưỡng cảnh báo cá nhân hóa | Lưu nhóm máu, bệnh nền, thuốc đang dùng, dị ứng, ngưỡng nhịp tim/huyết áp và danh bạ ưu tiên SOS ([medical_profile_sample.json](./configs/medical_profile_sample.json)). |

## 3. Đánh giá Logic Ước lượng Khoảng cách (Mét)

So với logic đo tốc độ ô tô (dùng công thức tam giác đồng dạng Pinhole Camera $D = (W_{\text{thật}} \times F) / W_{\text{pixel}}$), cách tiếp cận thuần Pinhole bị hạn chế trong nhà vì không thể biết trước chiều rộng thật của mọi đồ vật. Do đó, hệ thống sử dụng **`Depth-Anything-V2`** (nhánh Metric Depth cho không gian trong nhà, Apache-2.0) kết hợp cắt lõi 30–40% tâm bounding box của `MediaPipe` để lấy trung vị khoảng cách theo mét, và chỉ dùng Pinhole để hiệu chuẩn bổ sung khi gặp vật mốc có kích thước cố định (như khung cửa hoặc gạch nền). Chi tiết xem tại [08_uoc_luong_khoang_cach_camera.md](./docs/08_uoc_luong_khoang_cach_camera.md).

## 4. Danh sách 7 Repo GitHub Core Đã Rà soát README (Active + Permissive)

Sau khi rà soát trực tiếp qua GitHub API và đọc `README.md` gốc (lưu tại [docs/repo_reviews/](./docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md)), nhóm đã **loại bỏ** các repo yếu/ngừng bảo trì/dính bản quyền copyleft (`SCIA-Premium/CoughClassifier` [0 stars], `wadhwaniai/cough-against-covid` [Archived], `anu-shrivastava/DL-based-Cough-Sneeze-Detector` [6 stars], `isl-org/MiDaS` [Archived], `rhasspy/piper` [Archived, bản kế nhiệm `piper1-gpl` đổi sang GPL-3.0], `ultralytics` [AGPL-3.0]) và chốt **7 repo core đạt chuẩn**:

| Repository GitHub | Stars / Giấy phép | Vai trò trong Core | Điểm mạnh (từ README gốc) |
| :--- | :--- | :--- | :--- |
| `SYSTRAN/faster-whisper` | 26.8k \| MIT | STT & Từ khóa SOS | Nhanh gấp 4x `openai/whisper`, hỗ trợ `int8` CPU, đóng gói sẵn PyAV không cần FFmpeg rời. |
| `PaddlePaddle/PaddleOCR` | 92.9k \| Apache-2.0 | OCR hộp & đơn thuốc | Nhẹ, hỗ trợ 100+ ngôn ngữ (có tiếng Việt), xuất dữ liệu có cấu trúc. |
| `DepthAnything/Depth-Anything-V2` | 9.1k \| Apache-2.0 | Đo khoảng cách (mét) | Có bản Small (24.8M params) và nhánh Metric Depth cho không gian trong nhà. |
| `google-ai-edge/mediapipe` | 37.7k \| Apache-2.0 | Nhận diện đồ vật & Map | Chạy thời gian thực đa nền tảng, không vướng AGPL-3.0. |
| `librosa/librosa` | 9.0k \| ISC (≈ MIT) | Audio DSP | Chuẩn Python trích xuất Mel-Spectrogram, MFCC, cao độ giọng nói. |
| `speechbrain/speechbrain` | 11.9k \| Apache-2.0 | Sắc thái giọng & Y tế | Toolkit PyTorch chuẩn cho phân loại tiếng ho, khàn tiếng, hụt hơi, nói ngọng. |
| `hbldh/bleak` | 2.5k \| MIT | Kết nối Đồng hồ BLE | Python `asyncio` cross-platform (Win/Linux/macOS/Android) đọc GATT cảm biến. |

> **Ghi chú về TTS (Text-to-Speech):** Do `rhasspy/piper` đã archive và bản mới đổi sang GPL-3.0, giai đoạn MVP có thể dùng `edge-tts` cho tiếng Việt mượt mà (online), hoặc cân nhắc bản phát hành MIT cuối cùng của Piper / `hexgrad/kokoro` (Apache-2.0) khi tối ưu offline.
