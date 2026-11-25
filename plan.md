# KẾ HOẠCH PHÂN CÔNG & KIỂM THỬ TOÀN DIỆN (ĐẾM NGƯỢC DEMO 30/11)

> Kế hoạch ban đầu cho giai đoạn chuẩn bị demo 30/11/2026. Các mốc ngày bên dưới đã qua; hãy xác nhận lại người phụ trách và công việc còn mở trước khi dùng làm kế hoạch hiện hành.

---

## 1. Bảng Phân nhiệm Trọng tâm (Giai đoạn Về đích)

| Thành viên | Trọng tâm công việc | Trách nhiệm chính | Thư mục & Công cụ phụ trách |
| :--- | :--- | :--- | :--- |
| **Đức Huy (Lead)** | Kiến trúc hệ thống và hỗ trợ tích hợp | Reviewer; hỗ trợ xử lý lỗi và chuẩn bị bản demo. | Toàn bộ repo (`code/`, `models/`, `configs/`) |
| **Huy Phan** | **Kiểm thử Phần mềm, Test Code, Check Bug & Giao diện (QA/QC):** Chạy toàn bộ test suites, kiểm thử stress test WebSocket, bắt lỗi UI/UX trên nhiều màn hình, đo đạc độ trễ end-to-end. | Chạy test tự động, giả lập các ca lỗi (rớt mạng, camera lag, ảnh tối/mờ), lập biên bản bug log. | `code/test_*.py`, `web_caregiver/`, test API `/docs` & `/ws/*` |
| **Tuấn Anh** | **Test Data Mẫu vật, Soạn thảo Báo cáo NCKH & Kịch bản Demo:** Chuẩn bị tiền/thuốc thật để diễn tập, lập map JSON thực tế phòng demo, rà soát tài liệu Word `.docx` và đối chiếu tính mới. | Thu thập hiện vật demo, đối chiếu số liệu báo cáo khớp với code thực tế, diễn tập kịch bản thuyết trình. | `train_data/`, `configs/indoor_map_sample.json`, `docs/`, file `.docx` |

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

> **Mục tiêu:** Ghi nhận độ ổn định, lỗi và độ trễ trên cấu hình thử nghiệm; đặt ngưỡng đo cụ thể trước khi kết luận đạt.

#### 1. Chạy & Giám sát Bộ Test tự động:
- [ ] Chạy kiểm thử toàn bộ test suite định kỳ hàng ngày bằng lệnh:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
  ```
  *(Ghi lại số test đạt/không đạt và môi trường chạy; không coi tỷ lệ pass là bằng chứng về độ chính xác thực tế của mô hình.)*
- [ ] Chạy riêng bộ test kiểm định Thuốc & Tiền VNĐ:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s code -p "test_medicine_vnd.py" -v
  ```
- [ ] Chạy script benchmark để kiểm tra luồng và ghi rõ phương pháp/nguồn dữ liệu; không trình bày số liệu mô phỏng như kết quả thực tế:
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

> **Mục tiêu:** Chuẩn bị mẫu thử và đối chiếu hồ sơ với chức năng, dữ liệu và kết quả đã được xác minh.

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
  - Chỉ đưa số liệu vào báo cáo khi có tập dữ liệu, cách chia train/validation/test, cấu hình đo và kết quả có thể tái lập; nêu rõ nếu là benchmark mô phỏng hoặc nội bộ.
- [ ] Đối chiếu tài liệu train data, mã benchmark và kết quả thực có trong repo; cập nhật liên kết tới các file đang tồn tại.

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

## 3. Lịch Trình Lịch Sử Đếm Ngược Đến Ngày Demo (23/11 – 30/11/2026)

> Lịch dưới đây lưu kế hoạch ban đầu; không dùng như lịch hiện hành sau ngày demo.

| Ngày | Huy Phan (Test Code & UI Bug) | Tuấn Anh (Test Data, Docx & Demo) | Đức Huy (Lead Review) |
| :--- | :--- | :--- | :--- |
| **23/11** | Chạy test suite `test_medicine_vnd.py`, làm quen lệnh khởi động web server. | Chuẩn bị mẫu tiền/thuốc; đọc báo cáo đối chiếu. | Kiểm tra git và rà soát hệ thống. |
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
*Đây là kế hoạch lịch sử lập cho demo 30/11/2026. Mọi kết quả kiểm thử và lỗi phát hiện cần ghi kèm ngày, môi trường và phạm vi vào [docs/CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md).*
