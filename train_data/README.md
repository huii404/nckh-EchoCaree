# Hướng dẫn Tổ chức Dữ liệu Huấn luyện (`train_data/`)

1. **`raw/cough_audio/`**: Chứa các file `.wav` thu âm tiếng ho thật (ho khan, ho có đờm, nhiều độ tuổi/giới tính).
2. **`raw/normal_audio/`**: Chứa các file `.wav` tiếng ồn sinh hoạt bình thường (tiếng nói, TV, tiếng bước chân, tiếng gõ cửa) để mô hình học cách phân biệt và giảm báo giả.
3. **`raw/indoor_maps/`**: Chứa ảnh mặt bằng phòng, ảnh chụp đồ vật thực tế ở nhiều góc độ và điều kiện ánh sáng.
4. **`scripts/preprocess_audio.py`**: Chạy `python train_data/scripts/preprocess_audio.py` để tự động cắt audio 2 giây (16kHz) và xuất Mel-Spectrogram (`.npy`) vào `processed/spectrograms/`.
5. **`labels/`**: Lưu file `.csv` / `.json` ánh xạ tên file với nhãn tương ứng.
