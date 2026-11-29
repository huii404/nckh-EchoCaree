# Hướng dẫn Tổ chức Dữ liệu Huấn luyện (`train_data/`)

Các dataset nhập từ Downloads, tập YOLO gộp và checkpoint thử nghiệm đã được dọn ngày 2026-11-30 để giải phóng dung lượng. Hai model tiền và thuốc cũ vẫn nằm trong `models/`; dữ liệu gốc có từ trước trong `raw/` được giữ nguyên.

Tất cả dữ liệu phục vụ định hướng **Phần mềm Web/App – Không gian – Thuốc – Lối sống – Tiền VNĐ**.
> Xem bảng chi tiết nguồn dataset uy tín (COCO, NYU Depth V2, VAIPE, OpenFDA, UCI HAR, WISDM, SisFall, Common Voice, VIVOS) và giấy phép tại [docs/03_du_lieu_va_nguon_train_data.md](../docs/03_du_lieu_va_nguon_train_data.md).

## Cấu trúc thư mục

### 1. Dữ liệu thô (`train_data/raw/`)
- Các thư mục dưới đây là **đích dữ liệu dự kiến**, không khẳng định đã có dữ liệu. Theo kiểm kê checkout ngày 2026-11-30, `raw/` chỉ chứa `README.md`; dataset tải từ Downloads và bộ train gộp đã được dọn theo yêu cầu.
- **`raw/indoor_maps/`**: Đích dự kiến cho sơ đồ/ảnh tham chiếu đã đo; ảnh riêng lẻ chưa đủ cho định vị Trilateration nếu thiếu mốc và cấu hình đo.
- **`raw/medicine_boxes/`**: Đích dự kiến cho ảnh hộp/vỉ thuốc có nguồn, quyền và nhãn rõ. Không còn 420 ảnh mô tả trong tài liệu cũ ở checkout này.
- **`raw/vnd_currency/`**: Đích dữ liệu tiền phân loại; dữ liệu cũ tải thêm đã được xóa. Checkpoint tiền hiện còn trong `models/`.
- **`raw/vaipe/`**: Đích metadata/ảnh VAIPE sau khi tải và xác minh; chưa có dữ liệu trong checkout.
- **`raw/voice_samples/`**: Đích audio mẫu có quyền sử dụng; chưa có mẫu trong checkout.
- **`raw/lifestyle_logs/`**: Đích log/sensor có nguồn và consent; không giả định có nhật ký cá nhân trong repo.
  - CSV lối sống dự kiến: `date, distance_km, steps, wakeup_time, sleep_time, max_inactive_min, med_adherence_rate, is_anomaly`.
  - Telemetry gia tốc dự kiến: `timestamp, ax, ay, az, label`; dùng cho kiểm tra step/fall, không phải dữ liệu đo lâm sàng.

### 2. Dữ liệu sau xử lý (`train_data/processed/`)
- `processed/lifestyle_features/`: Tập đặc trưng lối sống sinh hoạt chuẩn hóa (`lifestyle_30d.csv`).
- `processed/map_features/`: Tọa độ mốc cố định và vector đặc trưng không gian.

### 3. File nhãn chuẩn (`train_data/labels/`)
- File gán nhãn `.csv` / `.json` phục vụ chia tập chuẩn **70% Train / 15% Val / 15% Test** (`splits.csv` và `splits_medicine.csv`) khi chạy pipeline huấn luyện kiểm định.

### 4. Scripts hỗ trợ (`train_data/scripts/`)
- `import_and_prepare_datasets.py`: Script tự động chuyển đổi bộ ảnh thật từ YOLO/Roboflow và VAIPE thành cấu trúc thư mục lớp chuẩn `train_data/raw/` và sinh split nhãn.
- `validate_datasets.py`: Script tự động kiểm tra tính hợp lệ của cấu trúc thư mục, số lượng ảnh, phân bố class và tỷ lệ split trước khi huấn luyện.
- `download_vaipe_dataset.py`: Script tự động đồng bộ taxonomy và ảnh mẫu từ bộ dữ liệu VAIPE.

> **Bảo mật:** Theo `.gitignore`, dữ liệu thô cá nhân trong `raw/` và `processed/` không được đẩy lên GitHub công khai. Chỉ commit file cấu hình mẫu `configs/*_sample.json`.

### Bộ CSV lối sống tổng hợp
- `processed/lifestyle_features/lifestyle_synthetic_30d.csv` là dữ liệu tổng hợp cho demo/kiểm tra pipeline, không phải nhật ký thực hay bằng chứng y tế. Không trộn với baseline của cá nhân và không dùng để kết luận hiệu năng trên người dùng thật.
- Xem `processed/lifestyle_features/README.md` để biết schema và lệnh kiểm tra.
