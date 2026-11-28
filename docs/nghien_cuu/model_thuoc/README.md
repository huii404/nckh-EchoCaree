# NGHIÊN CỨU & HUẤN LUYỆN MÔ HÌNH NHẬN DIỆN THUỐC Y TẾ

> **Dự án:** `nckh-EchoCaree` — Hệ thống Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị  
> **Phân hệ:** An toàn Dược phẩm & OCR Thuốc (`code/medicine_ocr/`)  
> **Trạng thái:** Đang trong quá trình tổng hợp dữ liệu và huấn luyện thực nghiệm

---

## 1. Mục Tiêu Nghiên Cứu
1. **Phân loại bao bì thuốc:** Tự động nhận diện kiểu dáng, màu sắc, hoa văn của hộp thuốc và vỉ thuốc phổ biến tại Việt Nam.
2. **Kiểm tra an toàn 3 lớp (Hybrid Tri-Layer Validation):**
   - *Lớp 1:* Trích xuất văn bản nhãn thuốc (tên, hàm lượng, hạn dùng) qua PaddleOCR.
   - *Lớp 2:* Phân loại hình thái hộp/vỉ thuốc bằng mạng CNN cục bộ (`models/medicine_box_classifier.pth`).
   - *Lớp 3:* Đối soát chéo với đơn thuốc và tiền sử dị ứng trong hồ sơ y tế bệnh nhân.
3. **Phát hiện cấu trúc vỉ thuốc (`BlisterPackDetector`):** Phân tích hình học viền cạnh (Contour Analysis) để khoanh vùng vỉ thuốc nhôm/nhựa, đếm số lượng viên còn lại và loại trừ vùng khuôn mặt người.

---

## 2. Nguồn Dữ Liệu & Pipeline Huấn Luyện

* **Bộ dữ liệu chuẩn VAIPE:** Tích hợp bộ dữ liệu dược phẩm VAIPE (VinUni-Illinois Smart Health Center) qua script `train_data/scripts/download_vaipe_dataset.py` và `code/medicine_ocr/vaipe_dataset.py`.
* **Dữ liệu tổng hợp (Synthetic Data Generator):** Script `code/medicine_ocr/train_medicine_classifier.py` hỗ trợ sinh ảnh mô phỏng điều kiện thực tế (chụp nghiêng, che khuất ngón tay, bóng gương vỏ nhôm, ánh sáng yếu).
* **Kiểm định dữ liệu:** Script `train_data/scripts/validate_datasets.py` tự động kiểm tra định dạng ảnh và độ cân bằng nhãn.

---

## 3. Nhật Ký Tiến Độ & Minh Chứng Thực Nghiệm

* [x] Xây dựng kiến trúc mô hình kiểm tra an toàn thuốc Hybrid 3 lớp (`medicine_checker.py`).
* [x] Tích hợp bộ phát hiện vỉ thuốc hình học chống nhận nhầm mặt người (`blister_detector.py`).
* [ ] Hoàn tất thu thập và làm sạch tập dữ liệu ảnh thuốc thực tế tại Việt Nam (`train_data/raw/medicine_train/`).
* [ ] Chạy huấn luyện mô hình phân loại đa lớp quy mô lớn và xuất checkpoint chính thức vào `models/medicine_box_classifier.pth`.
* [ ] Cập nhật bảng chỉ số (Accuracy, Precision, Recall, mAP), ma trận nhầm lẫn và biểu đồ huấn luyện vào thư mục này.

---
*Thư mục này sẽ được cập nhật đầy đủ đồ thị và hiện vật minh chứng ngay khi đợt huấn luyện mô hình thuốc quy mô lớn hoàn tất.*
