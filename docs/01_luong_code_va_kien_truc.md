# Luồng Code Chi Tiết (Python Core Architecture)

![Sơ đồ luồng code Python Core](./diagrams/04_luong_code_python.png)

## 1. Cấu trúc Thư mục `code/`

```text
code/
├── main_pipeline.py          # Bộ điều phối trung tâm (Orchestrator & Hybrid Router)
├── requirements.txt          # Các thư viện Python cốt lõi (librosa, mediapipe, whisper...)
├── audio_health/             # Phân hệ Y tế (nhận diện tiếng ho, hắt hơi, âm thanh bất thường)
│   ├── feature_librosa.py    # Trích xuất Mel-Spectrogram / MFCC từ audio 16kHz
│   └── cough_classifier.py   # Nạp model .tflite / .onnx để phân loại
├── map_vision/               # Phân hệ Bản đồ & Thị giác
│   ├── map_loader.py         # Đọc bản đồ ảnh hoặc file cấu trúc JSON/YAML
│   └── drift_detector.py     # Đối chiếu phát hiện sai lệch vị trí đồ vật (MediaPipe / OpenCV)
├── voice_io/                 # Tương tác giọng nói 2 chiều
│   ├── stt_whisper.py        # Chuyển giọng nói thành văn bản (openai/whisper - MIT)
│   └── tts_piper.py          # Chuyển văn bản thành giọng nói tiếng Việt (rhasspy/piper - MIT)
└── alerts/                   # Giám sát an toàn & Cảnh báo
    ├── imu_monitor.py        # Đọc tín hiệu cảm biến độ rung / gia tốc
    └── notifier.py           # Gửi cảnh báo khẩn cấp về thiết bị người thân
```

## 2. Cơ chế Hoạt động của `main_pipeline.py`
1. **Khởi tạo:** Nạp các mô hình cục bộ (`cough_model`, `whisper`, `piper`) và file bản đồ nhà gốc.
2. **Chạy đa luồng / bất đồng bộ (`asyncio` hoặc `threading`):**
   - Luồng 1 lắng nghe lệnh giọng nói từ người dùng.
   - Luồng 2 thu âm nền theo cửa sổ 2 giây để phát hiện tiếng ho / âm thanh y tế.
   - Luồng 3 đọc cảm biến độ rung (IMU) để phát hiện va chạm hoặc té ngã.
3. **Hybrid Router:** Ưu tiên xử lý cục bộ bằng Python Local AI để đảm bảo tốc độ và hoạt động khi mất mạng. Chỉ gọi External AI API khi cần suy luận ngữ cảnh phức tạp hoặc đồng bộ nhật ký sức khỏe lên Web/App.
