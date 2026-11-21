# Nghiên cứu Logic Ước lượng Khoảng cách (Mét) từ Camera Đơn

> **Mục tiêu:** Khi camera nhận diện được một đồ vật (ví dụ: *ghế*, *bàn*, *cửa*, *chướng ngại vật*), hệ thống đọc to cho người khiếm thị: **"Phía trước 1.5 mét có ghế, hơi lệch sang trái"**.

## 1. Đánh giá ý tưởng: Tận dụng logic đo tốc độ ô tô (Pinhole Camera / Triangle Similarity)

Trong các bài toán Python đo tốc độ ô tô bằng OpenCV, người ta thường dùng 1 trong 2 kỹ thuật:
1. **Tam giác đồng dạng (Triangle Similarity / Pinhole Camera):**
   $$D = \frac{W_{\text{thật}} \times F_{\text{tiêu cự}}}{W_{\text{pixel}}}$$
   - Trong đó $W_{\text{thật}}$ là chiều rộng thật của vật thể (mét), $F_{\text{tiêu cự}}$ là tiêu cự camera (pixel), $W_{\text{pixel}}$ là chiều rộng bounding box trên ảnh.
2. **Biến đổi phối cảnh (Perspective Transform / Homography):** Dùng cho camera cố định gắn trên cao nhìn xuống mặt đường phẳng.

### Ưu & Nhược điểm khi áp dụng cho người khiếm thị trong nhà:
- **Ưu điểm:** Rất nhẹ (thuần toán học + OpenCV, chạy tức thời trên CPU/Arduino/Raspberry Pi, không cần GPU).
- **Nhược điểm chí mạng:**
  - Công thức tam giác đồng dạng **bắt buộc phải biết trước chiều rộng thật ($W_{\text{thật}}$)** của từng đồ vật. Trong nhà có hàng trăm đồ vật kích thước khác nhau (ghế nhỏ vs ghế sofa, bàn ăn vs bàn trà, cái cốc, đôi dép...), nếu gán sai $W_{\text{thật}}$ thì khoảng cách tính ra sẽ **sai lệch hoàn toàn**.
  - Homography chỉ đúng khi camera gắn cố định, còn camera người khiếm thị đeo/cầm luôn bị rung lắc và thay đổi góc nghiêng.

---

## 2. Giải pháp Chuẩn & Hiện đại hơn: Monocular Metric Depth (`Depth-Anything-V2`)

Thay vì đoán kích thước thật của từng đồ vật, ta dùng **Monocular Metric Depth Estimation** từ repo **`DepthAnything/Depth-Anything-V2`** (**Apache-2.0**, 9.1k stars, có bản nhẹ `Small 24.8M params` và nhánh `metric_depth` huấn luyện sẵn cho không gian **trong nhà – Indoor Hypersim**):

### Luồng logic (Khung adapter đã có tại `code/map_vision/depth_estimator.py`, chờ nạp trọng số thật):
1. **Nhận diện vật thể (`google-ai-edge/mediapipe`):** Trả về tên vật thể (`label`) và khung bao (`bbox = [x1, y1, x2, y2]`) cùng hướng ngang (`trái / giữa / phải` dựa theo tâm $x_c$ của `bbox` so với chiều rộng ảnh).
2. **Ước lượng bản đồ độ sâu (`Depth-Anything-V2-Small Metric Indoor`):** Trả về ma trận độ sâu $H \times W$ nơi mỗi pixel mang giá trị khoảng cách trực tiếp tính bằng **mét**.
3. **Trích xuất khoảng cách vật thể (Chống nhiễu nền):**
   - Không lấy toàn bộ `bbox` (vì viền `bbox` hay dính tường phía sau).
   - Cắt vùng lõi **30%–40% ở tâm `bbox`** và lấy giá trị **trung vị (median)** hoặc **phân vị 25% (25th percentile)** để ra khoảng cách $d$ (mét) ổn định nhất.
4. **Hiệu chuẩn lai (Hybrid Calibration — Tùy chọn kết hợp logic Pinhole):**
   - Nếu vật thể thuộc nhóm có kích thước chuẩn cố định (ví dụ: khung cửa chuẩn 0.8–0.9m, gạch lát nền 60x60cm), dùng công thức Pinhole để **tự hiệu chuẩn hệ số tỷ lệ (scale factor)** cho Depth Map nhằm tăng độ chính xác tuyệt đối!
5. **Xuất câu chỉ dẫn giọng nói:** Làm tròn tới 0.5 mét (ví dụ: *"Cách 1.5 mét phía trước bên phải có ghế"* — dễ nghe và dễ ước lượng bước chân cho người khiếm thị).
