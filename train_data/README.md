# Hướng dẫn Tổ chức Dữ liệu Huấn luyện (`train_data/`)

Tất cả dữ liệu phục vụ định hướng **Phần mềm Web/App – Không gian – Thuốc – Lối sống – Tiền VNĐ**.
> Xem bảng chi tiết nguồn dataset uy tín (COCO, NYU Depth V2, VAIPE, OpenFDA, UCI HAR, WISDM, SisFall, Common Voice, VIVOS) và giấy phép tại [docs/03_du_lieu_va_nguon_train_data.md](../docs/03_du_lieu_va_nguon_train_data.md).

## Cấu trúc thư mục

### 1. Dữ liệu thô (`train_data/raw/`)
- **`raw/indoor_maps/`**: Ảnh mốc mặt bằng phòng, ảnh tham chiếu đồ vật thực tế (bàn, ghế, cửa, đồng hồ treo tường...). Dùng cho định vị Trilateration đa điểm & đo khoảng cách mét. *Lưu ý: Không cần train deep learning vì đã dùng MediaPipe COCO & Depth Anything V2 pretrained.*
- **`raw/medicine_boxes/`**: 420 ảnh mẫu dược phẩm Việt Nam thực tế (6 nhóm thuốc: amoxicillin, panadol_extra, berberin, paracetamol_500, oresol, efferalgan) trích xuất từ bộ dữ liệu thực tế VAIPE chuẩn hóa (gồm nhãn mặt trước, gân ép, vạch bẻ, hạn dùng, số đăng ký).
- **`raw/vnd_currency/`**: 3.732 ảnh chụp thật cho đủ 9 mệnh giá tiền Việt Nam (`1k`, `2k`, `5k`, `10k`, `20k`, `50k`, `100k`, `200k`, `500k` — trong đó `10k–500k` từ bộ *Vietnam Money recognize* và `1k–5k` từ bộ *Vietnamese Currency*).
- **`raw/vaipe/`**: Cơ sở dữ liệu và metadata dược phẩm Việt Nam chuẩn hóa theo dự án VAIPE (VinUni & VinIF) gồm 108 lớp dược phẩm, taxonomy tên hoạt chất và ảnh mẫu vỉ/viên thuốc.
- **`raw/voice_samples/`**: File âm thanh mẫu giọng nói tiếng Việt (.wav) phục vụ kiểm thử độ nhạy STT và lệnh cứu trợ SOS. *Lưu ý: Không cần train vì đã dùng PhoWhisper/faster-whisper pretrained.*
- **`raw/lifestyle_logs/`**:
  - Dữ liệu nhật ký lối sống dạng CSV (`date, distance_km, steps, wakeup_time, sleep_time, max_inactive_min, med_adherence_rate, is_anomaly`) phục vụ unsupervised fit cho `PyOD`.
  - Dữ liệu gia tốc 3 trục (`timestamp, ax, ay, az, label`) phục vụ kiểm thử đếm bước chân lọc rung tay & phát hiện té ngã 2 pha.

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
