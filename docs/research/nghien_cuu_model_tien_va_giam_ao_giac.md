# Nghiên Cứu Model Tiền VNĐ, Giảm Ảo Giác & Ổn Định Đa Khung Hình

> **Vị trí triển khai chính:** [`code/context_brain/unified_vision_engine.py`](file:///g:/Code/nckh-EchoCaree/code/context_brain/unified_vision_engine.py), [`code/vnd_currency/currency_recognizer.py`](file:///g:/Code/nckh-EchoCaree/code/vnd_currency/currency_recognizer.py)

---

## 1. Nguyên nhân Model Tiền VNĐ kém ổn định trên Camera thực tế
1. **Lệch miền Train vs Thực tế:** Model `vnd_currency_mobilenet.pth` (9 lớp `1000..500000`, đạt 87.8% trên test split crop sát viền) bị tụt độ tin cậy khi đưa nguyên khung hình webcam có nền bàn/áo vào resize `112x224`.
2. **Background Bias về tiền Cotton:** Các mệnh giá cotton (`1000`, `2000`, `5000`) có ~600 mẫu/lớp (gấp đôi polymer ~310–330 mẫu/lớp) và màu gần giống da tay/bàn gỗ, dễ kéo lệch dự đoán khi nền chiếm đa số.
3. **Nhảy model theo từng frame:** Nếu thông báo ghi đè trực tiếp trong 1 frame đơn lẻ, rung lắc nhẹ sẽ làm nhấp nháy thông báo giữa Vật cản / Thuốc / Tiền.

---

## 2. Giải pháp đã triển khai
- **Tiền VNĐ (`detect_currency`):**
  - Quét 5 vùng ROI (`center` + 4 góc phần tư), lọc nền đồng nhất (`np.std(crop) >= 25.0`).
  - Kiểm tra hình học contour hình chữ nhật (`1.5 <= aspect <= 2.6`, `rect_ratio >= 0.62`) để loại bỏ bề mặt không phải tờ tiền ở chế độ Auto.
- **Thuốc & Vỉ thuốc (`detect_medicine`):**
  - Loại trừ vùng chồng lấn `avoid_bboxes` (`keyboard`, `laptop`, `monitor`, `mouse`) và chặn phân loại hộp thuốc toàn khung hình khi thấy màn hình máy tính (`has_screen_obstacle`).
  - Ở Auto Mode chỉ chạy CNN hộp thuốc trên ROI ứng viên (`box`, `package`, `bottle`).
- **Ổn định theo thời gian (`_stabilize_detection` & Priority Arbiter):**
  - Yêu cầu xác nhận lặp trên cửa sổ trượt ($\ge 2$ frame gần nhất) và giữ trạng thái 0.5s để chống nhấp nháy.
  - Thứ tự ưu tiên bất biến: **Vật cản nguy hiểm ($\le 0.9\text{m}$ / cầu thang)** $\rightarrow$ **Thuốc** $\rightarrow$ **Tiền** $\rightarrow$ **Người / Cửa / Vật cản thường**.
