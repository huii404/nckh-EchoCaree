# TỔNG QUAN CÁC CÔNG TRÌNH NGHIÊN CỨU & HUẤN LUYỆN MÔ HÌNH AI
## Dự án: `nckh-EchoCaree` — Hệ thống Y tế & Đời sống cho Người Khiếm thị

> Thư mục này lưu trữ toàn bộ tài liệu nghiên cứu, hiện vật thực nghiệm, biểu đồ đánh giá (Loss, mAP, Confusion Matrix) và minh chứng khoa học cho các mô hình AI tự huấn luyện trong dự án.

---

## Danh Mục Các Mô Hình Nghiên Cứu

```
docs/nghien_cuu/
├── model_tien/                     # Nghiên cứu mô hình YOLOv8 nhận diện tiền polymer VNĐ
│   ├── images/                     # Toàn bộ biểu đồ PR curve, Confusion Matrix, batch test
│   └── README.md                   # Báo cáo minh chứng khoa học chi tiết (ĐÃ HOÀN TẤT)
└── model_thuoc/                    # Nghiên cứu mô hình phân loại bao bì & vỉ thuốc Việt Nam
    └── README.md                   # Mục tiêu, phương pháp và tiến độ thực nghiệm
```

---

### 1. [Mô hình Nhận diện Tiền Polymer Việt Nam (`model_tien/`)](./model_tien/README.md)
* **Trạng thái:** **Đã hoàn thành huấn luyện & Đã tích hợp thực tế**
* **Kiến trúc:** YOLOv8 Nano (`yolov8n`) được fine-tune chuyên biệt trên 12.022 ảnh gán nhãn đa góc độ bao phủ 9 mệnh giá tiền VNĐ.
* **Sản phẩm xuất xưởng:** `models/vnd_currency_yolo.pt` (6.47 MB).
* **Minh chứng khoa học:** Có đầy đủ bảng chỉ số $\text{mAP}_{50} = 51.13\%$, Recall $= 70.89\%$, đồ thị hội tụ, ma trận nhầm lẫn và ảnh đối chiếu dự đoán trên tập kiểm định trong thư mục [model_tien/images/](./model_tien/images/).

---

### 2. [Mô hình Nhận diện Thuốc Y Tế (`model_thuoc/`)](./model_thuoc/README.md)
* **Trạng thái:** **Đang trong quá trình tổng hợp dữ liệu & thử nghiệm**
* **Kiến trúc:** Mô hình kiểm tra an toàn Hybrid 3 lớp kết hợp MobileNet/ResNet phân loại vỏ hộp thuốc + PaddleOCR trích xuất tên thuốc/hạn dùng + Thuật toán hình học `BlisterPackDetector`.
* **Nguồn dữ liệu:** Bộ dữ liệu dược phẩm VAIPE (VinUni) và dữ liệu thuốc mẫu Việt Nam.
* **Lộ trình:** Sẽ cập nhật đầy đủ đồ thị huấn luyện và ma trận nhầm lẫn ngay khi hoàn tất đợt train quy mô lớn.

---
*Tài liệu được cập nhật tự động theo tiến độ nghiên cứu của nhóm đề tài `nckh-EchoCaree`.*
