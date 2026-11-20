# Hướng dẫn Tổ chức Dữ liệu Huấn luyện (`train_data/`)

Tất cả dữ liệu phục vụ định hướng **Phần mềm Web/App – Không gian – Thuốc – Lối sống**.
> Xem bảng chi tiết nguồn dataset uy tín (COCO, NYU Depth V2, VAIPE, OpenFDA, UCI HAR, WISDM, SisFall, Common Voice, VIVOS) và giấy phép tại [docs/03_du_lieu_va_nguon_train_data.md](../docs/03_du_lieu_va_nguon_train_data.md).

## Cấu trúc thư mục
1. **`raw/indoor_maps/`**: Ảnh mặt bằng phòng, ảnh chụp đồ vật thực tế ở nhiều góc độ và điều kiện ánh sáng (phục vụ nhận diện sai lệch bản đồ, định vị theo mốc cố định & đo khoảng cách mét). File mẫu cấu trúc đặt tại `configs/indoor_map_sample.json`.
2. **`raw/medicine_boxes/`**: Ảnh chụp hộp thuốc, vỉ thuốc, đơn thuốc tiếng Việt thực tế (phục vụ kiểm thử OCR thuốc & huấn luyện bộ phân loại bao bì thuốc Lớp 2).
3. **`raw/lifestyle_logs/`**:
   - Dữ liệu nhật ký lối sống dạng CSV (`date, distance_km, steps, wakeup_time, sleep_time, max_inactive_min, med_adherence_rate, is_anomaly`) phục vụ huấn luyện `PyOD`.
   - Dữ liệu gia tốc 3 trục (`timestamp, ax, ay, az, label`) phục vụ kiểm thử đếm bước chân & phát hiện té ngã.
4. **`processed/`**: Dữ liệu sau tiền xử lý (`map_features/`, `lifestyle_features/`).
5. **`labels/`**: File gán nhãn `.csv` / `.json` chia tập 70% Train / 15% Val / 15% Test.

> **Bảo mật:** Theo `.gitignore`, dữ liệu thô cá nhân trong `raw/` và `processed/` không được đẩy lên GitHub công khai. Chỉ commit file mẫu `configs/*_sample.json`.
