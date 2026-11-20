# Lộ trình Phát triển & Nghiên cứu Phần cứng Nhúng (Arduino)

![Lộ trình phát triển 3 giai đoạn](./diagrams/03_lo_trinh_phat_trien.png)

## 1. Giai đoạn 1: MVP Phần mềm (Web & Mobile App + API)
- **Mục tiêu:** Kiểm chứng logic hoạt động và trải nghiệm Voice-first UX nhanh nhất với chi phí thấp.
- **Thành phần:**
  - **Web / App:** Giao diện tối giản cho người khiếm thị (tương tác giọng nói toàn phần) và giao diện quản lý bản đồ + nhận cảnh báo dành cho người thân.
  - **Backend + API:** Tích hợp Speech-to-Text, Text-to-Speech, Vision/LLM API để xử lý yêu cầu và đối chiếu bản đồ.

## 2. Giai đoạn 2: Thu thập Dữ liệu Thực tế & Hybrid AI
- **Mục tiêu:** Giảm phụ thuộc vào API bên ngoài, tăng tốc độ phản hồi và độ chính xác trong không gian thực tế.
- **Công việc chính:**
  - Xây dựng bộ dữ liệu ảnh/bản đồ thực tế trong nhà.
  - Huấn luyện mô hình Deep Learning chạy cục bộ (Local AI) cho bài toán nhận diện đồ vật và phát hiện sai lệch bản đồ.
  - Thiết lập cơ chế điều phối (Router) giữa Local AI và External API.

## 3. Giai đoạn 3: Tối ưu Mô hình & Nhúng Phần cứng Arduino
- **Điều kiện triển khai:** Khi sản phẩm phần mềm đã ổn định và được cộng đồng đón nhận.
- **Hướng tối ưu hóa mô hình:**
  - Áp dụng kỹ thuật nén mô hình như lượng tử hóa (*Quantization*) và cắt tỉa tham số (*Pruning*) để giảm dung lượng và mức tiêu thụ RAM/Flash.
  - Chuyển đổi sang định dạng phù hợp cho vi điều khiển (ví dụ: TensorFlow Lite for Microcontrollers trên các dòng Arduino hỗ trợ AI/Edge hoặc bo mạch tương thích).
- **Hình thể thiết bị mục tiêu:**
  1. **Thiết bị đeo đầu (Head-mounted Wearable):** Thuận tiện hướng góc nhìn/cảm biến theo hướng di chuyển của đầu, tích hợp tai nghe dẫn truyền xương hoặc loa nhỏ.
  2. **Cây gậy thông minh (Smart Cane):** Gắn cảm biến đo độ rung, cảm biến khoảng cách và bộ phát cảnh báo trực tiếp ở thân/tay cầm gậy, kết nối không dây về thiết bị của người thân.

