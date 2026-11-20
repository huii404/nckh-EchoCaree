# TÀI LIỆU KỸ THUẬT CHI TIẾT: NỀN TẢNG WEB – APP – PYTHON ML HỖ TRỢ NGƯỜI KHIẾM THỊ & THEO DÕI LỐI SỐNG

## 1. Định hướng Sản phẩm (Thuần Phần mềm – Web – App, Khả thi cao)

Dự án tập trung giải quyết bài toán tự chủ sinh hoạt và an toàn cho người khiếm thị sống độc lập bằng **Web, Mobile App và Python Machine Learning** trên chính chiếc điện thoại sẵn có — **không phụ thuộc vào thiết bị y tế đo bên trong cơ thể** (đã loại bỏ nhịp tim, huyết áp, tiếng ho, đồng hồ chuyên dụng để đảm bảo tính thực tế và độ chính xác).

> Xem sơ đồ chuẩn Mermaid tại `docs/diagrams/`:
> - [01_kien_truc_tong_the.md](./docs/diagrams/01_kien_truc_tong_the.md)
> - [02_smart_sos_sequence.md](./docs/diagrams/02_smart_sos_sequence.md)
> - [03_distance_estimation_flow.md](./docs/diagrams/03_distance_estimation_flow.md)
> - [04_training_pipeline.md](./docs/diagrams/04_training_pipeline.md)

## 2. Đặc tả 4 Phân hệ Chức năng Cốt lõi

| Phân hệ | Đầu vào (Input) | Logic xử lý & Đầu ra (Output) |
| :--- | :--- | :--- |
| **1. Định hướng & Đo khoảng cách (mét)** | Giọng nói + Camera + Sơ đồ nhà (Ảnh/JSON) | `MediaPipe` nhận diện đồ vật + `Depth-Anything-V2-Small` (Metric Indoor) đo khoảng cách theo mét (lấy trung vị vùng lõi 30–40% bbox) + hiệu chuẩn Pinhole nếu có vật mốc chuẩn → Đọc to hướng & số mét. |
| **2. Quản lý & Nhận diện thuốc (OCR)** | Camera chụp hộp/đơn thuốc + Lịch uống thuốc | `PaddleOCR` (Apache-2.0) đọc tiếng Việt/Anh: tên thuốc, liều dùng, hạn sử dụng; nhắc uống thuốc 2 chiều & đồng bộ nhật ký cho người thân. |
| **3. Theo dõi Lối sống bên ngoài (Lifestyle Tracking)** | Cảm biến bước chân / GPS điện thoại + Nhật ký tương tác App | Thống kê **số km/bước đi mỗi ngày**, **khung giờ thức dậy / đi ngủ**; dùng **`PyOD`** phát hiện bất thường thói quen (quá giờ thức dậy quen thuộc, giảm vận động đột ngột, bất động lâu ban ngày) để hỏi thăm và báo người thân. |
| **4. Smart SOS Đa tầng & Hồ sơ y tế số** | Té ngã (gia tốc điện thoại) / Từ khóa khẩn cấp / Bất thường sinh hoạt | Xác minh **15–30 giây** lọc báo động giả. Nếu không phản hồi: phát còi + đọc to Hồ sơ y tế số (nhóm máu, bệnh nền, thuốc đang dùng, dị ứng) tại chỗ, đồng thời leo thang gửi GPS + Hồ sơ y tế số theo thứ tự ưu tiên tới nhiều người thân. |

## 3. Danh sách 6 Repo GitHub Core Đạt Chuẩn (Active + Permissive License)

Chi tiết đánh giá & file `README.md` gốc xem tại [REVIEW_TONG_HOP_CORE_REPOS.md](./docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md):

| Repository GitHub | Stars / Giấy phép | Vai trò làm nền/bàn đạp |
| :--- | :--- | :--- |
| `fastapi/fastapi` | 104.9k \| **MIT** | Backend Python kết nối Web/App & Python ML Core. |
| `yzhao062/pyod` | 10.0k \| **BSD-2-Clause** | Phát hiện bất thường lối sống (km/ngày, giờ ngủ/thức, bất động). |
| `SYSTRAN/faster-whisper` | 26.8k \| **MIT** | Nhận diện giọng nói (STT) & từ khóa SOS (nhanh gấp 4x Whisper gốc). |
| `PaddlePaddle/PaddleOCR` | 92.9k \| **Apache-2.0** | Đọc hộp thuốc & đơn thuốc tiếng Việt. |
| `DepthAnything/Depth-Anything-V2` | 9.1k \| **Apache-2.0** | Đo khoảng cách mét trong nhà (`Metric Depth Indoor`). |
| `google-ai-edge/mediapipe` | 37.7k \| **Apache-2.0** | Nhận diện đồ vật & sai lệch bản đồ (an toàn thay cho AGPL-3.0). |
