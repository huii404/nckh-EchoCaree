# Sơ đồ 4: Quy trình Thu thập Dữ liệu & Huấn luyện Mô hình (Mermaid)

> Sơ đồ này mô tả các nhánh nghiên cứu toàn dự án. Huấn luyện Lifestyle/PyOD không thuộc demo 30/11; phạm vi demo và các nhánh được hoãn được ghi tại [Sơ đồ 6](./06_pham_vi_demo_30_11.md). Chỉ báo kết quả benchmark có dữ liệu/provenance kiểm chứng được.

```mermaid
flowchart TD
    subgraph RAW["1. Dữ liệu thô thực tế (train_data/raw/)"]
        R1["indoor_maps/<br/>(Ảnh không gian phòng & vị trí đồ vật)"]
        R2["medicine_boxes/<br/>(Ảnh hộp thuốc, vỉ thuốc, đơn thuốc tiếng Việt)"]
        R4["vnd_currency/<br/>(Ảnh tiền polymer VNĐ 10k–500k nhiều góc độ)"]
        R3["lifestyle_logs/<br/>(Nhật ký số km/ngày, giờ thức dậy/ngủ, lịch uống thuốc)"]
    end

    subgraph PREP["2. Tiền xử lý & Chuẩn hóa (train_data/scripts/)"]
        P1["Vision: Resize, cân bằng sáng, gán nhãn JSON/CSV"]
        P2["Lifestyle: Làm sạch chuỗi thời gian, trích đặc trưng<br/>(độ lệch giờ dậy, trung bình km 7 ngày, khoảng bất động)"]
        P3["Chia tập: 70% Train / 15% Val / 15% Test"]
    end

    subgraph TRAIN["3. Huấn luyện & Tinh chỉnh"]
        T1["Fine-tune OCR thuốc & cấu hình nhận diện đồ vật"]
        T2["Train PyOD (IsolationForest / LOF)<br/>phát hiện bất thường lối sống cá nhân hóa"]
        T3["Đánh giá Precision, Recall, F1-Score<br/>(ưu tiên giảm báo động giả)"]
    end

    subgraph EXP["4. Đóng gói (models/)"]
        E1["Xuất .onnx / .pkl / .tflite cho Python Backend & Local"]
    end

    R1 --> P1
    R2 --> P1
    R4 --> P1
    R3 --> P2
    P1 --> P3
    P2 --> P3
    P3 --> T1
    P3 --> T2
    T1 --> T3
    T2 --> T3
    T3 -->|"Chưa đạt ngưỡng"| P3
    T3 -->|"Đạt ngưỡng"| E1
```
