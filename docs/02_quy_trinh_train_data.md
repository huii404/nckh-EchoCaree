# Quy trình Thu thập Dữ liệu & Huấn luyện Mô hình (`train_data/`)

![Quy trình thu thập dữ liệu và huấn luyện mô hình](./diagrams/05_quy_trinh_train_model.png)

## 1. Cấu trúc Thư mục `train_data/`

```text
train_data/
├── raw/                      # Dữ liệu thô thu thập từ thực tế
│   ├── cough_audio/          # File âm thanh tiếng ho (.wav, 16kHz, mono)
│   ├── normal_audio/         # Tiếng ồn nền sinh hoạt (nói chuyện, TV, bước chân...)
│   └── indoor_maps/          # Ảnh chụp phòng, sơ đồ bố trí đồ vật thực tế
├── processed/                # Dữ liệu sau tiền xử lý & tăng cường (Augmentation)
│   ├── spectrograms/         # Ảnh/tensor Mel-Spectrogram phục vụ train CNN/GRU
│   └── map_features/         # Ảnh đã chuẩn hóa kích thước & tọa độ đồ vật
├── labels/                   # File gán nhãn (.csv / .json)
└── scripts/                  # Script Python tiền xử lý và train
    └── preprocess_audio.py   # Cắt frame 2s & trích xuất Mel-Spectrogram bằng Librosa
```

## 2. Chi tiết Các bước Huấn luyện (Training Pipeline)

### Bước 1: Thu thập Data thực tế (Real-world Data)
- **Âm thanh y tế:** Thu âm tiếng ho thật (ho khan, ho có đờm, ho liên tục) kết hợp các mẫu tiếng ồn nền trong nhà để mô hình không bị báo giả (*false positive*) khi có tiếng TV hay tiếng gõ cửa. Có thể kết hợp thêm bộ dữ liệu mở từ `wadhwaniai/cough-against-covid` (Apache-2.0).
- **Bản đồ & Đồ vật:** Chụp ảnh không gian thực tế ở nhiều góc độ và điều kiện ánh sáng (sáng, tối, đèn vàng) để mô hình nhận diện sai lệch hoạt động ổn định.

### Bước 2: Tiền xử lý & Tăng cường dữ liệu (Preprocessing & Augmentation)
- **Audio:** Chuẩn hóa tần số lấy mẫu về `16000 Hz`, cắt thành từng đoạn `2.0 giây`, sau đó dùng `librosa.feature.melspectrogram` chuyển thành ma trận 2D. Tăng cường dữ liệu bằng cách thêm nhiễu trắng nhẹ, dịch thời gian (*time shift*), hoặc thay đổi cao độ (*pitch shift*).
- **Chia tập dữ liệu:** `70% Train` – `15% Validation` – `15% Test` (đảm bảo dữ liệu của cùng một người hoặc cùng một căn phòng không bị rò rỉ giữa Train và Test).

### Bước 3: Huấn luyện, Đánh giá & Đóng gói (Export)
- **Mô hình Audio:** Kiến trúc nhẹ như **2D-CNN** hoặc **CNN + GRU** (tham khảo `SCIA-Premium/CoughClassifier` và `anu-shrivastava/DL-based-Cough-Sneeze-Detector`).
- **Chỉ số đánh giá ưu tiên:** `Recall` (không bỏ sót ca ho/nguy hiểm) và `Precision` (hạn chế báo động giả làm phiền người thân).
- **Xuất mô hình:** Lưu dưới dạng `.onnx` hoặc `.tflite` (áp dụng lượng tử hóa `INT8` để chạy nhẹ trên Python Local và sẵn sàng nhúng Arduino ở Phase 3).
