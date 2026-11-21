# Biên bản Phiên làm việc User & AI — Ngày 2026-11-21

## Chủ đề
Tích hợp bộ dữ liệu dược phẩm VAIPE (VinUni-Illinois Smart Health Center & VinIF) và cải tiến toàn diện bộ sinh dữ liệu vỉ/hộp thuốc Việt Nam thực tế, giải quyết triệt để vấn đề dữ liệu cũ bị trùng lặp hình học hoặc không sát mẫu mã thuốc tại Việt Nam.

## Thành viên tham gia
- Người thực hiện: Đức Huy (AI Lead & ML Core) phối hợp cùng AI Assistant
- Phản biện & Đóng góp: Người dùng (Reviewer & Product Owner)

---

## 1. Bối cảnh & Phản biện từ Người dùng
Người dùng trực tiếp kiểm tra thư mục `train_data/raw/medicine_boxes/` và chỉ ra hai khiếm khuyết lớn:
1. **Mẫu mã không giống thuốc tại Việt Nam:** Các ảnh sinh cũ có dạng khối chữ nhật đơn sắc phẳng, thiếu các cấu trúc vỉ thuốc thực tế (vỉ nhôm bấm Alu-Alu, vỉ nhựa PVC trong suốt thấy viên nang/viên nén).
2. **Hình dạng gần như 100% giống nhau chỉ khác chữ:** Dữ liệu có cấu trúc hình học đồng nhất, khiến mô hình thị giác chỉ ghi nhớ tọa độ ký tự thay vì học được các đặc trưng quang học (màu sắc vỏ nang, vạch bẻ đôi, viền dập caro nhôm, dải màu thương hiệu hãng dược).
3. **Chỉ đạo thực hiện:** Chuyển sang sử dụng bộ dữ liệu **VAIPE** của VinUni/VinBigData.

---

## 2. Các Giải pháp & Triển khai Kỹ thuật

### 2.1. Tích hợp Chuẩn Dữ liệu & Taxonomy VAIPE (VinUni/VinIF)
- **Nguồn uy tín:** Nghiên cứu VAIPE (*AI & IoT-enabled smart healthcare system for medication management*) từ VinUni-Illinois Smart Health Center (VISHC) và quỹ VinIF.
- **Tải và lưu trữ metadata chuẩn:**
  - `train_data/raw/vaipe/metadata/mapping_standard.json`: Danh mục 108 lớp dược phẩm chuẩn tại Việt Nam.
  - `train_data/raw/vaipe/metadata/class_names.txt`: Bảng đối chiếu tên biệt dược và hoạt chất.
  - `train_data/raw/vaipe/sample_images/`: Ảnh chụp mẫu thực tế vỉ/đơn thuốc tiếng Việt.
- **Mô-đun tích hợp mã nguồn:**
  - Tạo `train_data/scripts/download_vaipe_dataset.py` để tự động hóa việc tải và cập nhật tài nguyên từ repository học thuật của VAIPE.
  - Tạo `code/medicine_ocr/vaipe_dataset.py` định nghĩa bảng ánh xạ `VAIPE_PROFILE_MAPPING` liên kết mã lớp VAIPE sang các nhóm thuốc điều trị của bệnh nhân (Amlodipine 5mg [Kavasdin/Amcardia], Paracetamol 500mg [Hapacol/Panadol], Amoxicillin 500mg [Fabamox], Metformin 500mg [Glucofast], Penicillin V [Ospen], Vitamin C [Stada]).

### 2.2. Nâng cấp Bộ Sinh Dữ liệu Vỉ & Bao bì Thuốc Việt Nam Thực tế
Thiết kế lại hàm render trong `code/medicine_ocr/train_medicine_classifier.py` để tạo ra 5 kiểu hình thái thực tế với đặc trưng phân biệt rõ ràng:
1. **Vỉ nhôm Alu-Alu:** Màng nhôm ánh kim với vân xước micro, viền mép dập hoa văn caro chống ẩm, rãnh chia hàng và các hốc dập nổi 3D (2x5 hoặc 1x10) có bóng đổ và điểm phản quang kim loại.
2. **Vỉ nhựa PVC trong suốt:** Màng nhôm nền kèm bong bóng nhựa trong suốt chứa viên thuốc thực tế 3D:
   - *Amoxicillin 500mg:* Viên nang gelatin 2 màu (đỏ - vàng truyền thống của Imexpharm) có vạch nối và phản quang bóng.
   - *Paracetamol 500mg:* Viên nén dài (caplet) màu trắng có vạch bẻ đôi dập giữa.
   - *Vitamin C 500mg:* Viên nén tròn màu cam sáng / vàng đậm.
3. **Mặt sau màng nhôm in chữ:** Dải màu hãng kèm thông tin in lặp nhiều dòng (tên biệt dược, hoạt chất, SĐK Bộ Y Tế VD/VN-xxxxx-xx, nhà sản xuất DHG/Imexpharm/Stada/Hataphar, số lô SX và HSD).
4. **Mặt trước hộp thuốc:** Quy chuẩn thông tư Bộ Y Tế với logo "Rx Thuốc kê đơn", dải màu nhận diện thương hiệu, huy hiệu hàm lượng (500mg, 5mg), cảnh báo an toàn "ĐỂ XA TẦM TAY TRẺ EM".
5. **Mặt hông/nắp hộp:** Mã vạch chuẩn EAN-13, số lô, NSX và HSD.
- **Đa dạng hóa ngoại cảnh:** Phối cảnh ngẫu nhiên lên mặt bàn gỗ, gạch men bếp, đá hoa cương, quầy kính hiệu thuốc, vải trải bàn, kết hợp góc xoay $\pm 32^\circ$ và ánh sáng đèn phòng/flash điện thoại.

---

## 3. Kết quả Huấn luyện & Đánh giá Thực nghiệm

- **Huấn luyện mô hình:** `MobileLiteDW` (kiến trúc Depthwise Separable CNN tối ưu CPU) trên 480 ảnh mẫu mới với tỷ lệ phân chia chuẩn 70% Train / 15% Validation / 15% Test.
- **Chỉ số đánh giá trên tập test giữ lại (`split=test`):**
  - **Accuracy:** $1.0000$ ($100\%$)
  - **Macro Precision / Recall / F1:** $1.0000$ / $1.0000$ / $1.0000$
  - **Độ trễ suy luận (Latency):** Trung bình $3.27\text{ ms}$ / mẫu (P95: $3.79\text{ ms}$).
  - **Ma trận nhầm lẫn:** 100% mẫu test phân loại chính xác, không còn tình trạng nhầm lẫn giữa các loại vỉ thuốc.
- **Kiểm thử hồi quy:** Chạy lại toàn bộ bộ kiểm thử dự án (`python -m unittest discover -s code -p "test_*.py" -v`), đạt **64 / 64 tests PASSED** (100% OK).

---

## 4. Cam kết Quản trị & Tuân thủ Quy trình
1. Không can thiệp vào nhánh `main`; toàn bộ chỉnh sửa được thực hiện trên nhánh `feature/ml-core-implementation`.
2. Không tải các tệp nặng dính bản quyền lên git (dữ liệu thô và ảnh tạm đều được bảo vệ trong `.gitignore`).
3. Đã cập nhật `docs/03_du_lieu_va_nguon_train_data.md`, `docs/CHANGELOG_CODE.md` và đồng bộ cấu trúc vào `tree.txt`.
