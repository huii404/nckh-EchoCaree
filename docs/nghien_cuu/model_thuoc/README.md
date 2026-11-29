# Phân hệ nhận diện và kiểm tra thuốc — Benchmark & Đánh giá Mô hình

> **Dự án:** `nckh-EchoCaree` — Hệ thống Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị  
> **Phân hệ:** Nhận diện & Kiểm tra An toàn Thuốc (`code/medicine_ocr/`, `models/medicine_box_classifier.pth`)  
> **Ngày chạy benchmark đối chiếu:** 2026-11-30

---

## 1. Kiến trúc phân hệ thuốc trong repo

Phân hệ xử lý thuốc hoạt động theo kiến trúc **Hybrid 3 lớp** trong [`code/medicine_ocr/medicine_checker.py`](../../../code/medicine_ocr/medicine_checker.py):
1. **Lớp 1 — OCR nhãn thuốc (`MedicineOCREngine`)**: Đọc tên thuốc, hàm lượng, hạn sử dụng (HSD đầy đủ ngày/tháng/năm) và đối chiếu hồ sơ dị ứng/đơn thuốc. Nếu không đọc được HSD hoặc độ tin cậy thấp sẽ trả `NEEDS_VERIFICATION`, không tự kết luận `SAFE`.
2. **Lớp 2 — Phân loại bao bì/vỉ thuốc offline (`models/medicine_box_classifier.pth`)**: Mô hình PyTorch `mobile_lite_dw` (~181 KB, đầu vào `128×128`), phân loại 6 nhóm thuốc quen thuộc.
3. **Lớp 3 — External Vision API Fallback (tùy chọn)**: Chỉ gọi khi bật `VISION_FALLBACK_ENABLED=true` và có API key hợp lệ trong `.env`.

Ngoài ra còn có `BlisterPackDetector` (`code/medicine_ocr/blister_detector.py`) dùng quy tắc hình học phát hiện vùng vỉ thuốc. Các thành phần giải quyết tác vụ khác nhau; không phải là một model YOLO detector nhiều lớp duy nhất.

---

## 2. Dữ liệu & Cấu hình Benchmark

- **Hàm đánh giá:** `evaluate_medicine_benchmark()` trong [`code/medicine_ocr/train_medicine_classifier.py`](../../../code/medicine_ocr/train_medicine_classifier.py)
- **Checkpoint kiểm định:** `models/medicine_box_classifier.pth` (kiến trúc `mobile_lite_dw`)
- **Nguồn dữ liệu kiểm định:** [`train_data/raw/medicine_boxes/splits.csv`](../../../train_data/raw/medicine_boxes/splits.csv) — **420 ảnh** thuộc 6 lớp (70 ảnh/lớp), gồm ảnh chụp crop thực tế (`*_real_*.png`) và ảnh tăng cường/tổng hợp (`*_aug_*.png`):
  - `train`: 300 ảnh (50 ảnh/lớp)
  - `val`: 60 ảnh (10 ảnh/lớp)
  - `test`: 60 ảnh (10 ảnh/lớp)
- **Môi trường chạy:** CPU (`torch`, `weights_only=False`, batch size 1 đo độ trễ từng ảnh).

---

## 3. Kết quả Benchmark thực nghiệm (2026-11-30)

### 3.1. Tổng hợp chỉ số trên tập `test` và `val`

| Tập đánh giá | Số mẫu ($n$) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg Latency (CPU) | P95 Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test (`split="test"`)** | 60 | **88.33%** (53/60) | **89.16%** | **88.33%** | **88.00%** | **7.058 ms/ảnh** | **7.429 ms/ảnh** |
| **Val (`split="val"`)** | 60 | **88.33%** (53/60) | **90.64%** | **88.33%** | **86.84%** | **4.748 ms/ảnh** | **6.525 ms/ảnh** |

### 3.2. Chi tiết theo từng lớp trên tập `test` ($n = 60$, 10 mẫu/lớp)

| Tên thuốc (Class) | Precision | Recall | F1-score | Support | Ghi chú lỗi phân loại |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Vitamin C 500mg** | 90.91% | 100.00% | **95.24%** | 10 | Nhận diện đúng 10/10 mẫu |
| **Amlodipine 5mg** | 100.00% | 90.00% | **94.74%** | 10 | 1 mẫu nhầm sang Penicillin V |
| **Amoxicillin 500mg** | 100.00% | 90.00% | **94.74%** | 10 | 1 mẫu nhầm sang Paracetamol 500mg |
| **Metformin 500mg** | 83.33% | 100.00% | **90.91%** | 10 | Nhận diện đúng 10/10 mẫu |
| **Penicillin V** | 75.00% | 90.00% | **81.82%** | 10 | 1 mẫu nhầm sang Vitamin C 500mg |
| **Paracetamol 500mg** | 85.71% | 60.00% | **70.59%** | 10 | 2 mẫu nhầm sang Penicillin V, 2 mẫu sang Metformin 500mg |

### 3.3. Biểu đồ trực quan (tập `test`)

| Ma trận nhầm lẫn (Confusion Matrix) | Precision / Recall / F1 theo lớp |
| :---: | :---: |
| ![Confusion Matrix Test](./images/confusion_matrix_test.png) | ![Per-Class Metrics Test](./images/per_class_metrics_test.png) |

---

## 4. Giới hạn & Lưu ý triển khai thực tế

- **Phạm vi dữ liệu:** Bộ `train_data/raw/medicine_boxes/` gồm 6 nhóm thuốc cố định (kết hợp mẫu thật và mẫu tổng hợp/augmentation); chưa đại diện cho toàn bộ thuốc ngoài hiệu thuốc hay các góc chụp mờ, chói sáng mạnh trên camera điện thoại thực tế. Dataset thuốc tải từ Downloads và dữ liệu train gộp trước đó đã được xóa ngày 2026-11-30 để giải phóng dung lượng.
- **Độ trễ:** `7.058 ms/ảnh` là thời gian tiền xử lý + forward pass PyTorch của riêng classifier Lớp 2 trên CPU; không bao gồm thời gian chạy PaddleOCR Lớp 1, truyền frame WebSocket hay đọc TTS.
- **An toàn y tế:** Kết quả phân loại thị giác chỉ mang tính hỗ trợ nhận biết sơ bộ. Hệ thống không thay thế kiểm tra của dược sĩ/bác sĩ hoặc người giám hộ.
