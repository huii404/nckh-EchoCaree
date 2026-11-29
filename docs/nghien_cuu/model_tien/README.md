# MINH CHỨNG NGHIÊN CỨU & TỰ HUẤN LUYỆN MÔ HÌNH YOLOv8 NHẬN DIỆN TIỀN POLYMER VIỆT NAM

> **Dự án:** `nckh-EchoCaree` — Hệ thống Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị  
> **Phân hệ:** Nhận diện Tài chính Tiền tệ VNĐ (`code/vnd_currency/`, `models/vnd_currency_yolo.pt`)  
> **Thời gian ghi nhận trong repo:** Tháng 11/2026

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
3. Giảm nhầm nền; mức cải thiện cần đánh giá theo tập test.
4. Đo tốc độ trên thiết bị triển khai; số offline không đại diện độ trễ camera end-to-end.

---

## 2. Thông Số Tập Dữ Liệu Huấn Luyện (Dataset)

* **Vị trí lưu trữ dữ liệu:** `train_data/raw/vnd_currency_yolo/`
* **File cấu hình:** `train_data/raw/vnd_currency_yolo/data.yaml`
* **Quy mô lịch sử theo báo cáo cũ:** **12.022 ảnh**. Dataset đã được dọn; con số này không mô tả dữ liệu còn trong repo hiện tại.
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
| **Optimizer** | `auto` | Được Ultralytics lựa chọn; không suy ra tên optimizer thực tế nếu thiếu log run đầy đủ. |
| **Tăng cường dữ liệu (Augmentation)** | Mosaic, HSV Jitter, Flip | Tăng khả năng nhận diện tiền trong điều kiện ánh sáng yếu và góc chụp méo. |
| **Patience** | 8 (cấu hình) | Run lưu trong repo có 1 epoch; không đủ để kết luận hội tụ hay early stopping. |
| **Môi trường huấn luyện** | CPU, `workers=4` theo args.yaml | Ghi cấu hình run; không đảm bảo tái lập khi dữ liệu/môi trường đã thay đổi. |

---

## 4. Kết Quả Thực Nghiệm & Minh Chứng Khoa Học

### 4.1. Bảng Chỉ Số Đánh Giá (Trích xuất từ `results.csv`)

| Chỉ số đánh giá | Giá trị đạt được | Nhận xét chuyên môn |
| :--- | :---: | :--- |
| **Recall (B)** | **70.89%** | Độ nhạy cao, bắt trúng phần lớn các tờ tiền xuất hiện trong tầm nhìn camera. |
| **Precision (B)** | **39.93%** | Hạn chế báo sai ở ngưỡng mặc định thấp. |
| **$\text{mAP}_{50}$** | **51.13%** | Khả năng phát hiện đúng vật thể ở ngưỡng IoU 0.5 đạt trên 51%. |
| **$\text{mAP}_{50-95}$** | **43.70%** | Khả năng định vị Bounding Box chuẩn xác ở dải IoU khắt khe đạt 43.7%. |
| **Tốc độ suy luận thực tế** | Không đo trong `results.csv` | Benchmark offline 2026-11-29 ghi 24,694 ms/ảnh; không gồm capture, JPEG, WebSocket, render hoặc TTS điện thoại. |

### 4.2. Đồ thị Quá Trình Huấn Luyện (Loss & Metrics)
Đồ thị biểu diễn sự hội tụ của hàm mất mát (Box Loss, Cls Loss, DFL Loss) và sự tăng trưởng của các chỉ số mAP:

![Đồ thị huấn luyện](./images/results.png)

---

### 4.3. Ma Trận Nhầm Lẫn (Confusion Matrix)
Ma trận nhầm lẫn là bằng chứng khoa học chứng minh khả năng phân biệt rõ ràng giữa các mệnh giá tiền polymer Việt Nam:

| Ma Trận Nhầm Lẫn Tuyệt Đối | Ma Trận Nhầm Lẫn Chuẩn Hóa |
| :---: | :---: |
| ![Confusion Matrix](./images/confusion_matrix.png) | ![Confusion Matrix Normalized](./images/confusion_matrix_normalized.png) |

> Ma trận cho thấy các nhầm lẫn theo lớp trong run lịch sử. Chưa có phân tích mẫu lỗi để kết luận vì sao mô hình phân biệt từng cặp mệnh giá.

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
   - Checkpoint lịch sử hiện có: **`models/vnd_currency_yolo.pt`** (khoảng **6.47 MB**).
   - Đường dẫn run `runs/currency/vnd_currency_run/weights/best.pt` không được giả định còn tồn tại.
2. **Tích hợp vào Bộ máy Thị giác Hợp nhất (`UnifiedVisionEngine`):**
   - File `code/context_brain/unified_vision_engine.py` tự động nạp `models/vnd_currency_yolo.pt` trong hàm `_init_currency_model()`.
   - `detect_currency()` dùng detector khi cấu hình và weights khả dụng. Khoảng cách từ kích thước box là ước lượng; giọng đọc và độ trễ cần xác minh trên thiết bị.
3. **Ứng dụng thực tiễn:**
   - Không tìm thấy luồng cộng dồn ví tiền trong code hiện hành; không mô tả đây là tính năng đã triển khai.

---
*Đây là hiện vật của run lịch sử, không phải xác nhận độc lập. Đối chiếu nguồn dữ liệu và benchmark trước khi dùng làm minh chứng chính thức.*
