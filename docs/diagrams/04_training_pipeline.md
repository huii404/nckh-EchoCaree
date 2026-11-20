# Sơ đồ 4: Quy trình Thu thập Dữ liệu & Huấn luyện Mô hình (Mermaid)

```mermaid
flowchart TD
    subgraph RAW["1. Dữ liệu thô thực tế (train_data/raw/)"]
        R1["cough_audio/ & voice_tone/<br/>(Ho, khàn tiếng, hụt hơi, nói ngọng)"]
        R2["normal_audio/<br/>(Tiếng ồn sinh hoạt giảm báo giả)"]
        R3["indoor_maps/ & medicine_boxes/<br/>(Phòng ốc & hộp/đơn thuốc thực tế)"]
    end

    subgraph PREP["2. Tiền xử lý & Tăng cường (train_data/scripts/)"]
        P1["Audio: Chuẩn hóa 16kHz, cắt 2s<br/>Librosa → Mel-Spectrogram / MFCC"]
        P2["Vision: Resize, cân bằng sáng,<br/>gán nhãn JSON/CSV (labels/)"]
        P3["Chia tập: 70% Train / 15% Val / 15% Test<br/>(Không rò rỉ cùng người / cùng phòng)"]
    end

    subgraph TRAIN["3. Huấn luyện & Đánh giá"]
        T1["Train Audio ML (SpeechBrain / CNN-GRU)<br/>& Fine-tune OCR / Map Classifier"]
        T2["Đánh giá Precision, Recall, F1-Score<br/>& Confusion Matrix"]
    end

    subgraph EXP["4. Tối ưu & Xuất mô hình (models/)"]
        E1["Xuất .onnx / .tflite cho Python Local"]
        E2["INT8 Quantization cho thiết bị đeo / Edge"]
    end

    R1 --> P1
    R2 --> P1
    R3 --> P2
    P1 --> P3
    P2 --> P3
    P3 --> T1
    T1 --> T2
    T2 -->|"Chưa đạt ngưỡng"| P3
    T2 -->|"Đạt ngưỡng"| E1
    E1 --> E2
```
