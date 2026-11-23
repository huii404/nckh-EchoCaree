# KẾ HOẠCH PHÂN CÔNG & KIỂM THỬ TOÀN DIỆN (ĐẾM NGƯỢC DEMO 30/11)

> **Cập nhật ngày 23/11/2026:** Đức Huy (Lead) đã hoàn thành toàn bộ khối lượng cốt lõi của hệ thống (~75–80% dự án bao gồm Machine Learning Core, Huấn luyện mô hình Tiền/Thuốc từ dataset thật, Context State Machine, Backend FastAPI/WebSocket, và Tinh gọn Web Dashboard).
> Kế hoạch từ nay đến ngày 30/11 chuyển trọng tâm sang **Kiểm thử độc lập (Test Code, Test Data, Check Bug) & Hoàn thiện Hồ sơ Báo cáo NCKH** do **Huy Phan** và **Tuấn Anh** phụ trách.

---

## 1. Bảng Phân nhiệm Trọng tâm (Giai đoạn Về đích)

| Thành viên | Trọng tâm công việc | Trách nhiệm chính | Thư mục & Công cụ phụ trách |
| :--- | :--- | :--- | :--- |
| **Đức Huy (Lead)** | **Kiến trúc Hệ thống & Hỗ trợ kỹ thuật cao tầng:** Giám sát tích hợp, sửa lỗi P0/P1 nếu phát sinh, đóng băng mã nguồn (Code Freeze). | *Đã hoàn thành 75-80% khối lượng dự án.* Hỗ trợ kỹ thuật và chốt bản release demo. | Toàn bộ repo (`code/`, `models/`, `configs/`) |
| **Huy Phan** | **Kiểm thử Phần mềm, Test Code, Check Bug & Giao diện (QA/QC):** Chạy toàn bộ test suites, kiểm thử stress test WebSocket, bắt lỗi UI/UX trên nhiều màn hình, đo đạc độ trễ end-to-end. | Chạy test tự động, giả lập các ca lỗi (rớt mạng, camera lag, ảnh tối/mờ), lập biên bản bug log. | `code/test_*.py`, `web_caregiver/`, test API `/docs` & `/ws/*` |
| **Tuấn Anh** | **Test Data Mẫu vật, Soạn thảo Báo cáo NCKH & Kịch bản Demo:** Chuẩn bị tiền/thuốc thật để diễn tập, lập map JSON thực tế phòng demo, rà soát 100% tài liệu Word `.docx` và đối chiếu tính mới. | Thu thập hiện vật demo, đối chiếu số liệu báo cáo khớp với code thực tế, diễn tập kịch bản thuyết trình. | `train_data/`, `configs/indoor_map_sample.json`, `docs/`, file `.docx` |

---

## 2. Danh mục Công việc Cụ thể cho Từng Thành viên

### A. Đức Huy — Đã hoàn thành (Core Architecture & ML) — Giữ vai trò Reviewer

- [x] **ML & Vision:** Tích hợp Depth-Anything-V2 metric depth, MediaPipe Object Detector, Haptic alert, và Pinhole calibration.
- [x] **Dữ liệu thật & Retrain Model:** Trích xuất 1.922 ảnh tiền thật Roboflow (Val Acc 96.53%) và 420 ảnh thuốc VAIPE (Val Acc 88.33%), train lại 2 model lightweight CPU < 5ms.
- [x] **Cơ chế An toàn 3 lớp:** PaddleOCR tiếng Việt + Model Lớp 2 + Fallback Lớp 3; trả về `NEEDS_VERIFICATION` khi ảnh mờ hoặc mâu thuẫn.
- [x] **State Machine & Audio:** Quản lý 6 pha ngữ cảnh, Audio Priority Queue ngắt lời (Preemption) khi gặp vật cản sát người.
- [x] **Backend & Alert Router:** FastAPI + WebSocket realtime, chống lặp dedupe 5s, kiểm định map JSON, theo dõi telemetry freshness.
- [x] **Tinh gọn Giao diện Caregiver:** Đưa bản đồ JSON và Live freshness lên đầu, ẩn tab lối sống theo đúng phạm vi demo 30/11.

---

### B. Huy Phan — Phụ trách Test Code, Check Bug & Stress Test Web UI

> **Mục tiêu:** Đảm bảo hệ thống chạy liên tục $\ge 30$ phút không crash, không rò rỉ bộ nhớ, và giao diện phản hồi mượt mà dưới 100ms.

#### 1. Chạy & Giám sát Bộ Test tự động:
- [ ] Chạy kiểm thử toàn bộ test suite định kỳ hàng ngày bằng lệnh:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
  ```
  *(Yêu cầu: Ghi nhận 100% Pass; nếu có test fail, lập tức mở issue hoặc báo Đức Huy fix).*
- [ ] Chạy riêng bộ test kiểm định Thuốc & Tiền VNĐ:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s code -p "test_medicine_vnd.py" -v
  ```
- [ ] Chạy script đánh giá benchmark mô hình để lấy số liệu thực tế:
  ```powershell
  .\.venv\Scripts\python.exe code/evaluation/run_benchmarks.py
  ```

#### 2. Kiểm thử Web Dashboard Caregiver (`web_caregiver/`):
- [ ] Khởi động server bằng lệnh chuẩn:
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn api.server:app --app-dir code --host 127.0.0.1 --port 8000
  ```
- [ ] Kiểm thử hiển thị trên 3 kích thước màn hình: Laptop (1920x1080), Máy tính bảng (iPad) và Điện thoại di động (Responsive).
- [ ] Kiểm thử nút **Xác nhận (Acknowledge)** cảnh báo: bấm xác nhận và kiểm tra xem trạng thái sự kiện có chuyển từ "Chờ xử lý" sang "Đã xác nhận" hay không.
- [ ] Kiểm thử vẽ bản đồ 2D (`Canvas`): kiểm tra xem các mốc cố định (bàn, ghế, cửa) và chấm đỏ vị trí người có vẽ đúng tỷ lệ phòng học hay không.
- [ ] Bật/tắt nút "Mô phỏng dữ liệu" (Demo Data) và nút "Reset Demo" để đảm bảo giao diện không bị treo khi luồng camera ngắt kết nối.

#### 3. Bắt Bug & Kiểm thử Biên (Edge Cases):
- [ ] **Mất kết nối mạng / Rớt WebSocket:** Thử tắt mạng wifi hoặc ngắt kết nối client để xem web có hiển thị badge `DISCONNECTED` và tự động reconnect sau 3–5 giây không.
- [ ] **Ảnh camera quá tối / mờ / rung tay:** Dùng ảnh đen xì hoặc ảnh rung lắc đưa vào API `/api/v1/medicine/check` và `/api/v1/currency/recognize`, kiểm tra xem hệ thống có từ chối an toàn (`NEEDS_VERIFICATION` / `UNRECOGNIZED`) hay không (tuyệt đối không được đoán bừa).
- [ ] **Ghi nhận Bug Log:** Lập file danh sách lỗi phát hiện được tại `docs/chat_logs/bug_tracker_demo.md` theo mẫu: `[Mức độ P0/P1/P2] Mô tả lỗi - Cách tái hiện - Ảnh chụp màn hình`.

---

### C. Tuấn Anh — Phụ trách Test Data Thực tế, Rà soát Tài liệu NCKH & Kịch bản Demo

> **Mục tiêu:** Chuẩn bị đầy đủ mẫu vật lý thực tế phục vụ demo ngày 30/11 và hoàn thiện hồ sơ thuyết minh NCKH chính xác 100% theo code thực tế.

#### 1. Chuẩn bị Mẫu vật Demo & Test Data Thực tế:
- [ ] **Tiền polymer VNĐ thật:** Chuẩn bị đủ 6 mệnh giá tiền mặt sạch đẹp phẳng phiu (10.000đ, 20.000đ, 50.000đ, 100.000đ, 200.000đ, 500.000đ) để đưa trước camera khi ban giám khảo yêu cầu.
- [ ] **Vỏ hộp / Vỉ thuốc thật:** Chuẩn bị ít nhất 3–4 loại thuốc thông dụng có trong danh mục hỗ trợ: *Panadol Extra (đỏ), Paracetamol 500mg, Berberin, Oresol, Amoxicillin*.
- [ ] **Khảo sát & Đo đạc Phòng Demo:**
  - Đo kích thước thực tế căn phòng diễn ra buổi demo (chiều dài, chiều rộng theo mét).
  - Xác định vị trí 2–3 vật mốc cố định (ví dụ: Bàn giáo viên, Cửa ra vào, Bảng viết).
  - Cập nhật số liệu thực tế đó vào file [configs/indoor_map_sample.json](file:///g:/Code/nckh-EchoCaree/configs/indoor_map_sample.json).
  - Chạy lệnh kiểm tra tính hợp lệ của bản đồ:
    ```powershell
    .\.venv\Scripts\python.exe -c "from code.map_vision.drift_detector import validate_indoor_map; print(validate_indoor_map('configs/indoor_map_sample.json'))"
    ```

#### 2. Rà soát & Đồng bộ Báo cáo NCKH (`.docx`):
- [ ] Mở file `y_tuong_vide_coding.docx` và hồ sơ dự thi `Mau1_HoSoMoTa_BangA.docx`:
  - **Sửa lại tên đề tài chuẩn:** Đồng bộ thành **`nckh-EchoCaree`** (tránh tên trùng lặp cũ).
  - **Minh bạch hóa tính mới:** Không viết "tự sáng chế model thị giác AI", mà viết chuẩn theo khoa học: *"Tích hợp và tối ưu mô hình thị giác máy tính gọn nhẹ trên CPU, kết hợp cơ chế cascade an toàn 3 lớp (PaddleOCR + MobileNet + Vision API), cơ chế định vị trong nhà dựa trên bản đồ mốc cố định JSON và bộ não điều phối ưu tiên âm thanh đa mức"*.
  - **Cập nhật số liệu thực nghiệm chuẩn:**
    - Tiền VNĐ: Độ chính xác **95.49%**, F1-score **0.9547**, độ trễ **3.08ms/ảnh**.
    - Bao bì thuốc VAIPE: Độ chính xác **88.33%**, F1-score **0.8800**, độ trễ **4.29ms/ảnh**.
    - Khoảng cách an toàn cảnh báo rung/bíp: Dưới **1.0 mét** (vùng nguy hiểm).
- [ ] Rà soát tài liệu [docs/03_du_lieu_va_nguon_train_data.md](file:///g:/Code/nckh-EchoCaree/docs/03_du_lieu_va_nguon_train_data.md) và [docs/evaluation_summary.md](file:///g:/Code/nckh-EchoCaree/docs/evaluation_summary.md) xem có chỗ nào bị lệch số liệu với thực tế hay không.

#### 3. Xây dựng Kịch bản Trình bày Demo (Script 7 phút):
- [ ] Viết kịch bản chi tiết theo từng phút (Minute-by-minute) cho buổi demo 30/11:
  - **Phút 1–2:** Đặt vấn đề, giới thiệu thiết bị người dùng (điện thoại/camera) và màn hình người giám hộ Caregiver.
  - **Phút 3:** Demo nhận diện vật cản & khoảng cách + bản đồ phòng học (đưa camera lại gần bàn ghế -> hệ thống bíp/rung và báo khoảng cách).
  - **Phút 4:** Demo nhận diện Tiền VNĐ (đưa tờ 100k, 200k -> đọc đúng mệnh giá và cộng tổng).
  - **Phút 5:** Demo đọc Thuốc an toàn (đưa hộp Panadol -> đọc tên, thành phần; thử che mờ -> hệ thống yêu cầu chụp lại, chứng minh không khẳng định an toàn ẩu).
  - **Phút 6:** Demo Cảnh báo hai chiều & SOS khẩn cấp (kêu "cứu tôi với" -> máy đếm ngược 15s và đẩy cảnh báo tức thời lên Dashboard người giám hộ).
  - **Phút 7:** Tóm tắt ưu thế, giá trị nhân văn và trả lời câu hỏi phản biện của hội đồng.
- [ ] Chuẩn bị sẵn 01 video quay màn hình dự phòng (Backup Video Demo) phòng trường hợp mạng hội trường chập chờn hoặc thiết bị gặp sự cố.

---

## 3. Lịch Trình Chi Tiết Đếm Ngược Đến Ngày Demo (23/11 – 30/11)

| Ngày | Huy Phan (Test Code & UI Bug) | Tuấn Anh (Test Data, Docx & Demo) | Đức Huy (Lead Review) |
| :--- | :--- | :--- | :--- |
| **23/11 (Hôm nay)** | Chạy test suite `test_medicine_vnd.py`, làm quen lệnh khởi động web server. | Chuẩn bị 6 tờ tiền VNĐ thật + 3 hộp thuốc thật; đọc báo cáo đối chiếu mới. | Kiểm tra git, merge code vào main, rà soát hệ thống. |
| **24/11 (D-6)** | Test toàn diện các nút trên Web Caregiver; kiểm tra responsive trên mobile. | Khảo sát phòng demo, cập nhật tọa độ mốc vào `indoor_map_sample.json`. | Review các vấn đề UI phát sinh. |
| **25/11 (D-5)** | Test ca lỗi: ảnh tối đen, ảnh mờ, mất mạng WebSocket; ghi nhận bug tracker. | Rà soát và sửa toàn bộ số liệu kỹ thuật trong file Word `y_tuong_vide_coding.docx`. | Fix các bug P0/P1 nếu phát hiện. |
| **26/11 (D-4)** | Đo độ trễ thời gian thực (Camera -> TTS -> Dashboard) trên laptop demo. | Soạn bản nháp Kịch bản thuyết trình Demo 7 phút; in hồ sơ NCKH. | Tối ưu độ trễ pipeline nếu cần. |
| **27/11 (D-3)** | **ĐÓNG BĂNG CODE:** Không sửa thêm tính năng; test luồng ổn định 30 phút. | Quay 01 video backup demo các tính năng chính dự phòng rủi ro. | Tạo bản sao lưu dự phòng (Release Tag v1.0-demo). |
| **28/11 (D-2)** | Diễn tập test thực tế với mẫu vật thật của Tuấn Anh; kiểm tra mic/loa ngoài. | Thuyết trình thử theo kịch bản 7 phút, bấm giờ chính xác. | Đóng vai ban giám khảo hỏi xoáy đáp xoay. |
| **29/11 (D-1)** | Sạc đầy pin laptop, kiểm tra webcam, micro, loa bíp, dây cáp nối màn hình. | Đóng gói mẫu vật demo vào túi gọn gàng; in slide và bản tóm tắt phát cho giám khảo. | Tổng duyệt lần cuối, động viên tinh thần cả nhóm. |
| **30/11** | **HỖ TRỢ KỸ THUẬT DEMO:** Bật server, theo dõi telemetry HUD trực tiếp. | **THUYẾT TRÌNH CHÍNH:** Cầm mẫu vật thao tác trước camera và giải trình trước hội đồng. | Điều phối chung và hỗ trợ trả lời câu hỏi chuyên sâu ML. |

---

## 4. Bảng Lệnh Tiêu Chuẩn Nhanh Cho Huy Phan & Tuấn Anh

```powershell
# 1. Chạy Web Dashboard & Backend Server:
.\.venv\Scripts\python.exe -m uvicorn api.server:app --app-dir code --host 127.0.0.1 --port 8000

# 2. Chạy bộ kiểm thử tự động Thuốc & Tiền:
.\.venv\Scripts\python.exe -m unittest discover -s code -p "test_medicine_vnd.py" -v

# 3. Kiểm tra tính toàn vẹn của file Bản đồ nhà JSON:
.\.venv\Scripts\python.exe -c "from code.map_vision.drift_detector import validate_indoor_map; print(validate_indoor_map('configs/indoor_map_sample.json'))"

# 4. Kiểm tra phân bố và tính hợp lệ của dataset:
.\.venv\Scripts\python.exe train_data/scripts/validate_datasets.py
```

---
*Kế hoạch này được áp dụng nghiêm ngặt từ ngày 23/11/2026. Mọi kết quả kiểm thử và lỗi phát hiện phải được cập nhật vào [docs/CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md).*
