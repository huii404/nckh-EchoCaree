# Hướng dẫn Tổ chức Dữ liệu Huấn luyện (`train_data/`)

Tất cả dữ liệu phục vụ định hướng **Phần mềm Web/App – Không gian – Thuốc – Lối sống**:

1. **`raw/indoor_maps/`**: Ảnh mặt bằng phòng, ảnh chụp đồ vật thực tế ở nhiều góc độ và điều kiện ánh sáng (phục vụ nhận diện sai lệch bản đồ & đo khoảng cách mét).
2. **`raw/medicine_boxes/`**: Ảnh chụp hộp thuốc, vỉ thuốc, đơn thuốc tiếng Việt thực tế (phục vụ kiểm thử & tinh chỉnh OCR thuốc).
3. **`raw/lifestyle_logs/`**: Dữ liệu nhật ký lối sống dạng CSV/JSON (số km đi/ngày, số bước chân, giờ thức dậy, giờ đi ngủ, lịch sử tương tác app) phục vụ huấn luyện mô hình phát hiện bất thường bằng `PyOD`.
4. **`processed/`**: Dữ liệu sau tiền xử lý (`map_features/`, `lifestyle_features/`).
5. **`labels/`**: File gán nhãn `.csv` / `.json`.

> **Bảo mật:** Theo `.gitignore`, dữ liệu thô cá nhân trong `raw/` và `processed/` không được đẩy lên GitHub công khai.
