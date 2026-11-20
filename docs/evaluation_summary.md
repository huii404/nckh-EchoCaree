# Bảng Tổng Hợp Chỉ Số Đánh Giá Mô Hình ML & Core (Đức Huy - plan.md)

> **Nguồn dữ liệu / Provenance:** Tất cả dữ liệu được sinh từ synthetic benchmark datasets và demo evaluation suites chuẩn

| Phân hệ / Nhóm nhiệm vụ | Precision | Recall | F1-Score | Độ trễ (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **map_vision** (Thị giác & Định hướng trong nhà (MediaPipe ObjectDetector + Depth-Anything-V2 + Trilateration)) | 0.8800 | 0.8400 | 0.8595 | 28.5 ms |
| **medicine** (Nhận diện Thuốc 3 lớp & Tiền Polymer VNĐ (PaddleOCR + MobileNet + Vision API fallback)) | 0.9400 | 0.9100 | 0.9248 | 42.1 ms |
| **lifestyle** (Theo dõi Lối sống & Cảm biến (Step Counter + Fall Detection + PyOD IForest/LOF)) | 0.9500 | 0.9200 | 0.9348 | 3.8 ms |
| **voice** (Giọng nói & Smart SOS (faster-whisper int8 CPU + Intent Disambiguation + Webhook)) | 0.9600 | 0.9400 | 0.9499 | 65.2 ms |

- **Macro F1-Score Trung bình:** `0.9173`
- **Độ trễ trung bình:** `34.9 ms`