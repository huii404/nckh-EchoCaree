# Bảng Tổng Hợp Chỉ Số Đánh Giá Mô Hình ML & Core

> [!NOTE]
> **Lưu ý về nguồn gốc chỉ số (Provenance & Technical Boundaries):**
> Các chỉ số Precision, Recall, F1-Score và độ trễ trong bảng dưới đây được sinh từ bộ kịch bản kiểm thử mô phỏng nội bộ (`code/evaluation/run_benchmarks.py`) nhằm kiểm tra luồng tích hợp phần mềm, độ trễ xử lý và hợp đồng dữ liệu end-to-end.
> Đây **chưa phải là kết quả đánh giá lâm sàng hoặc thực nghiệm diện rộng trên tập dữ liệu người dùng thật ngoài đời**. Chất lượng thực tế của mô hình vẫn đang trong giai đoạn thử nghiệm kỹ thuật trước ngày demo 30/11/2026.

| Phân hệ / Nhóm nhiệm vụ | Precision | Recall | F1-Score | Độ trễ (ms) | Ghi chú & Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **map_vision** (Thị giác & Định hướng trong nhà: MediaPipe + Depth-Anything-V2 + Landmark Localizer) | 0.8800 | 0.8400 | 0.8595 | 25.5 ms | **Trọng tâm Demo:** Tích hợp với sơ đồ phòng `indoor_map_sample.json`, đo khoảng cách mét vùng lõi. |
| **medicine** (Nhận diện Thuốc & Tiền VNĐ: PaddleOCR + VietOCR + MobileLiteDW + MobileNet) | 0.9400 | 0.9100 | 0.9248 | 35.1 ms | **Trọng tâm Demo:** Đọc tên/HSD thuốc (trả `NEEDS_VERIFICATION` khi mờ); nhận diện 6 mệnh giá tiền polymer VNĐ. |
| **lifestyle** (Theo dõi Lối sống & Cảm biến: Step Counter + Fall Detection + PyOD IForest/LOF) | 0.9500 | 0.9200 | 0.9348 | 3.1 ms | **Nhánh mở rộng:** Học không giám sát trên chuỗi CSV 30 ngày (tạm hoãn khỏi checklist demo 30/11). |
| **voice** (Giọng nói & Smart SOS: faster-whisper int8 CPU / PhoWhisper CT2 + Intent Classification) | 0.9600 | 0.9400 | 0.9499 | 55.0 ms | **Lớp dùng chung:** Nhận diện lệnh giọng nói tiếng Việt offline, đếm ngược xác minh 15–30s. |

- **Macro F1-Score Trung bình (Mô phỏng):** `0.9173`
- **Độ trễ trung bình:** `29.7 ms` (Đạt yêu cầu phản hồi thời gian thực trên CPU Laptop)
