# Nghiên cứu Tổng quan Kỹ thuật: Hệ thống Hỗ trợ Người Khiếm thị & Y tế

## 1. Bối cảnh & Bài toán Kỹ thuật

Dự án giải quyết 5 nhóm vấn đề thực tế trong sinh hoạt và sức khỏe hằng ngày của người khiếm thị:

| STT | Vấn đề thực tế | Yêu cầu kỹ thuật tương ứng |
| :--- | :--- | :--- |
| 1 | Nhiều người khiếm thị sống một mình, thiếu hỗ trợ trực tiếp | Hệ thống tự vận hành qua giọng nói (Voice-first UX), gửi cảnh báo từ xa cho người thân |
| 2 | Sức khỏe & khả năng đi lại hạn chế, dễ va vấp | Cảm biến đo độ rung / IMU phát hiện va chạm, té ngã theo thời gian thực |
| 3 | Không gian trang trí nội thất ảnh hưởng đến vị trí đồ vật | Lưu trữ bản đồ không gian (Map ảnh/file) và cơ chế phát hiện sai lệch vị trí |
| 4 | Người thân đến chăm sóc khó nhớ đúng vị trí đã setup | Giao diện Web/App đồng bộ sơ đồ bố trí chuẩn giữa người khiếm thị và người thân |
| 5 | Dấu hiệu bệnh lý (ho kéo dài, khó thở, kêu cứu) khó phát hiện kịp thời khi ở một mình | Phân hệ **Y tế thụ động (Python ML)**: nhận diện tiếng ho, hắt hơi, âm thanh bất thường và cảnh báo sớm |

## 2. Python ML Core & Kiến trúc Hybrid AI

![Kiến trúc tổng thể hệ thống](./diagrams/01_kien_truc_tong_the.png)

- **Python là ngôn ngữ cốt lõi (Core ML):** Toàn bộ pipeline xử lý âm thanh (`librosa`), mô hình phân loại tiếng ho / âm thanh y tế (`TensorFlow/Keras` hoặc `PyTorch`), nhận diện giọng nói (`openai/whisper`) và thị giác máy tính (`mediapipe`) được xây dựng bằng **Python**. Các thành phần giao diện Web/App hoặc phần cứng sẽ lựa chọn linh hoạt theo từng giai đoạn.
- **Hybrid AI (Local AI + External API):**
  1. **Python Local AI:** Xử lý offline/độ trễ thấp cho nhận diện bản đồ, đối chiếu sai lệch và phân loại tiếng ho.
  2. **External AI API:** Giảm tải cho Local AI, xử lý ngôn ngữ tự nhiên (NLP) và tổng hợp báo cáo ngữ cảnh đa dạng.

