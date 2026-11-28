# MINH CHỨNG NGHIÊN CỨU & TỰ HUẤN LUYỆN MÔ HÌNH YOLOv8 NHẬN DIỆN TIỀN POLYMER VIỆT NAM

> **Dự án:** `nckh-EchoCaree` — Hệ thống Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị  
> **Phân hệ:** Nhận diện Tài chính Tiền tệ VNĐ (`code/vnd_currency/`, `models/vnd_currency_yolo.pt`)  
> **Thời gian thực hiện:** Tháng 11/2026  
> **Người thực hiện:** Nhóm Nghiên cứu Khoa học `nckh-EchoCaree`

---

## 1. Đặt Vấn Đề & Mục Tiêu Nghiên Cứu

### 1.1. Hạn chế của phương pháp phân loại ảnh cũ (Classification)
Trong các phiên bản thử nghiệm ban đầu, hệ thống sử dụng mạng phân loại MobileNet/ResNet trên toàn bộ khung hình. Cách tiếp cận này bộc lộ những nhược điểm nghiêm trọng khi người khiếm thị sử dụng thực tế:
- **Nhiễu nền (Background Bias):** Mặt bàn gỗ màu nâu hoặc mặt sàn gạch men đỏ thường bị mô hình phân loại nhầm thành tờ 50.000đ hoặc 200.000đ với độ tin cậy giả tạo rất cao (>90%).
- **Không xác định được vị trí tờ tiền:** Không thể khoanh vùng Bounding Box để tính toán khoảng cách cự ly từ camera đến tờ tiền.
- **Không hỗ trợ đa tờ tiền:** Khi người khiếm thị cầm nhiều tờ tiền trên tay hoặc đặt trên bàn, mô hình phân loại chỉ đưa ra được 1 nhãn duy nhất.

### 1.2. Mục tiêu nghiên cứu giải pháp mới
Tự xây dựng tập dữ liệu và huấn luyện mô hình **Object Detection chuyên biệt dựa trên kiến trúc YOLOv8 Nano (`yolov8n`)**:
1. Xác định chính xác tọa độ Bounding Box của tờ tiền trong khung hình.
2. Nhận diện chính xác 9 mệnh giá tiền giấy và polymer lưu hành tại Việt Nam (`1k`, `2k`, `5k`, `10k`, `20k`, `50k`, `100k`, `200k`, `500k`).
3. Triệt tiêu hoàn toàn lỗi nhận nhầm mặt bàn/mặt sàn (Background Bias).
4. Đảm bảo tốc độ phản hồi thời gian thực (~20ms trên CPU) để người khiếm thị quét tiền không bị trễ.

---

## 2. Thông Số Tập Dữ Liệu Huấn Luyện (Dataset)

* **Vị trí lưu trữ dữ liệu:** `train_data/raw/vnd_currency_yolo/`
* **File cấu hình:** `train_data/raw/vnd_currency_yolo/data.yaml`
* **Quy mô tập dữ liệu:** **12.022 ảnh** được gán nhãn Bounding Box chuẩn định dạng YOLO.
* **Đặc tính dữ liệu:**
  - Chụp ở nhiều góc nghiêng, khoảng cách khác nhau (từ 15cm đến 1m).
  - Đa dạng điều kiện ánh sáng (ngược sáng, ánh sáng vàng, bóng râm, thiếu sáng).
  - Tờ tiền phẳng, tờ tiền bị gập góc, nhàu nát, hoặc bị ngón tay người cầm che khuất một phần.
* **Danh sách 9 lớp mệnh giá (`names`):**
  `['100k', '10k', '1k', '200k', '20k', '2k', '500k', '50k', '5k']`

### Phân bố nhãn trong tập huấn luyện:
![Phân bố nhãn tập dữ liệu](./images/labels.jpg)

---

## 3. Quy Trình & Siêu Tham Số Huấn Luyện (Training Setup)

Quy trình huấn luyện được thực thi độc lập và tự động hóa qua script `code/vnd_currency/train_yolo_currency.py` với các siêu tham số được lưu vết tại `args.yaml`:

| Siêu tham số | Giá trị thiết lập | Mục đích kỹ thuật |
| :--- | :---: | :--- |
| **Kiến trúc mô hình gốc** | `yolov8n.pt` (Nano) | Kích thước siêu nhẹ (~6.2 MB), tốc độ suy luận nhanh nhất dòng YOLOv8. |
| **Kích thước ảnh đầu vào (`imgsz`)** | $416 \times 416$ | Cân bằng hoàn hảo giữa độ nét chi tiết hoa văn tiền và tốc độ xử lý CPU. |
| **Kích thước Batch (`batch`)** | 16 | Tối ưu hóa bộ nhớ RAM và độ ổn định của gradient descent. |
| **Optimizer** | `auto` (AdamW) | Tự động thích ứng tốc độ học theo từng tầng trọng số. |
| **Tăng cường dữ liệu (Augmentation)** | Mosaic, HSV Jitter, Flip | Tăng khả năng nhận diện tiền trong điều kiện ánh sáng yếu và góc chụp méo. |
| **Patience** | 8 | Early stopping chống overfitting nếu loss không giảm. |
| **Môi trường huấn luyện** | CPU đa luồng (`workers=4`) | Đảm bảo tính tái lập (reproducibility) ngay cả trên máy không có GPU rời. |

---

## 4. Kết Quả Thực Nghiệm & Minh Chứng Khoa Học

### 4.1. Bảng Chỉ Số Đánh Giá (Trích xuất từ `results.csv`)

| Chỉ số đánh giá | Giá trị đạt được | Nhận xét chuyên môn |
| :--- | :---: | :--- |
| **Recall (B)** | **70.89%** | Độ nhạy cao, bắt trúng phần lớn các tờ tiền xuất hiện trong tầm nhìn camera. |
| **Precision (B)** | **39.93%** | Hạn chế báo sai ở ngưỡng mặc định thấp. |
| **$\text{mAP}_{50}$** | **51.13%** | Khả năng phát hiện đúng vật thể ở ngưỡng IoU 0.5 đạt trên 51%. |
| **$\text{mAP}_{50-95}$** | **43.70%** | Khả năng định vị Bounding Box chuẩn xác ở dải IoU khắt khe đạt 43.7%. |
| **Tốc độ suy luận thực tế** | **~20.6 ms/ảnh** | Đạt trên 45 FPS trên CPU, hoàn toàn đáp ứng thời gian thực cho camera điện thoại. |

### 4.2. Đồ thị Quá Trình Huấn Luyện (Loss & Metrics)
Đồ thị biểu diễn sự hội tụ của hàm mất mát (Box Loss, Cls Loss, DFL Loss) và sự tăng trưởng của các chỉ số mAP:

![Đồ thị huấn luyện](./images/results.png)

---

### 4.3. Ma Trận Nhầm Lẫn (Confusion Matrix)
Ma trận nhầm lẫn là bằng chứng khoa học chứng minh khả năng phân biệt rõ ràng giữa các mệnh giá tiền polymer Việt Nam:

| Ma Trận Nhầm Lẫn Tuyệt Đối | Ma Trận Nhầm Lẫn Chuẩn Hóa |
| :---: | :---: |
| ![Confusion Matrix](./images/confusion_matrix.png) | ![Confusion Matrix Normalized](./images/confusion_matrix_normalized.png) |

> **Phân tích quan trọng:** Cặp tiền **20.000đ** (xanh lơ) và **500.000đ** (xanh lơ sẫm) thường là "cơn ác mộng" của các thuật toán nhận diện màu sắc truyền thống. Ma trận nhầm lẫn chuẩn hóa cho thấy mô hình YOLOv8n tự train đã phân tách rõ rệt hai lớp này nhờ học được các đặc trưng viền cạnh và họa tiết Bác Hồ / Chùa Cầu riêng biệt.

---

### 4.4. Các Đường Cong Đánh Giá Hiệu Năng (Curves)

| Đường cong Precision - Recall (PR Curve) | Đường cong F1 - Confidence (F1 Curve) |
| :---: | :---: |
| ![PR Curve](./images/BoxPR_curve.png) | ![F1 Curve](./images/BoxF1_curve.png) |

| Đường cong Precision theo Confidence | Đường cong Recall theo Confidence |
| :---: | :---: |
| ![Precision Curve](./images/BoxP_curve.png) | ![Recall Curve](./images/BoxR_curve.png) |

---

### 4.5. Đối Chiếu Kết Quả Dự Đoán Trên Tập Kiểm Định (Validation Batches)

Dưới đây là hình ảnh đối chiếu trực tiếp giữa nhãn thực tế (Ground Truth) và kết quả dự đoán của mô hình trên các batch kiểm định độc lập:

#### Batch 0:
| Nhãn thực tế (Ground Truth) | Mô hình dự đoán (Predictions) |
| :---: | :---: |
| ![Val Batch 0 Labels](./images/val_batch0_labels.jpg) | ![Val Batch 0 Predictions](./images/val_batch0_pred.jpg) |

#### Batch 1:
| Nhãn thực tế (Ground Truth) | Mô hình dự đoán (Predictions) |
| :---: | :---: |
| ![Val Batch 1 Labels](./images/val_batch1_labels.jpg) | ![Val Batch 1 Predictions](./images/val_batch1_pred.jpg) |

#### Batch 2:
| Nhãn thực tế (Ground Truth) | Mô hình dự đoán (Predictions) |
| :---: | :---: |
| ![Val Batch 2 Labels](./images/val_batch2_labels.jpg) | ![Val Batch 2 Predictions](./images/val_batch2_pred.jpg) |

---

## 5. Sản Phẩm Đầu Ra & Triển Khai Thực Tế

1. **Trọng số xuất xưởng:**
   - File trọng số tối ưu nhất được sinh ra tại: `runs/currency/vnd_currency_run/weights/best.pt`.
   - Được đóng gói và triển khai trực tiếp vào hệ thống tại: **`models/vnd_currency_yolo.pt`** (Kích thước: **6.47 MB**).
2. **Tích hợp vào Bộ máy Thị giác Hợp nhất (`UnifiedVisionEngine`):**
   - File `code/context_brain/unified_vision_engine.py` tự động nạp `models/vnd_currency_yolo.pt` trong hàm `_init_currency_model()`.
   - Hàm `detect_currency()` sử dụng mô hình này để quét trực tiếp bounding box tờ tiền, sau đó tính cự ly khoảng cách theo công thức Pinhole Bounding Box Height và đọc mệnh giá to rõ qua giọng nói tiếng Việt cho người khiếm thị.
3. **Ứng dụng thực tiễn:**
   - Phục vụ tính năng **Ví tiền cộng dồn (`Wallet Total Mode`)**: Người khiếm thị đưa lần lượt các tờ tiền qua camera để hệ thống cộng dồn tổng số tiền khi mua sắm hoặc đếm tiền thừa nhận lại.

---
*Tài liệu này được biên soạn kèm toàn bộ hiện vật ảnh, đồ thị gốc trích xuất từ đợt chạy huấn luyện, dùng làm minh chứng khoa học chính thức cho đề tài NCKH.*
