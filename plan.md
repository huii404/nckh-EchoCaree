# KẾ HOẠCH PHÂN CÔNG CÔNG VIỆC NHÓM (3 THÀNH VIÊN)

Tài liệu này phân chia chi tiết vai trò, danh sách nhiệm vụ dạng **checkbox (`- [ ]`)** để từng thành viên tự tích hoàn thành, và lộ trình phối hợp giữa **Đức Huy (Lead ML & Core)**, **Huyphan (Code phần dễ & UI)** và **Tuấn Anh (Research & Tài liệu `.docx`, No Code)** theo đúng nội quy tại [quy_tac_lam_viec.md](./quy_tac_lam_viec.md).

---

## 1. Bảng Phân vai Tổng quan

| Thành viên               | Thế mạnh & Vai trò chính                                                                                                                                                                  | Mức độ code đảm nhận                                                                                                       | Nhánh Git / Thư mục phụ trách                                                                                                                       |
| :------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Đức Huy (Lead)** | **AI / Machine Learning & Kiến trúc Core:** Xây dựng, huấn luyện, tối ưu mô hình ML, xử lý luồng thời gian thực (WebSocket) và tích hợp hệ thống.                   | **Khó / Chuyên sâu:** Computer Vision, Depth, OCR+ML, PyOD, STT, Backend FastAPI/WebSocket, Smart SOS.                  | `feature/ml-core-*`(`code/map_vision/`, `code/lifestyle_tracker/`, `code/sos_engine/`, `code/api/`, `code/medicine_ocr/medicine_checker.py`) |
| **Huyphan**          | **Code phần dễ (Frontend Web & Script phụ trợ):** Hoàn thiện giao diện Dashboard Người giám hộ, cấu hình mẫu, script sinh dữ liệu test & kiểm thử.                    | **Dễ / Cơ bản:** HTML/CSS/JS (`web_caregiver/`), JSON config, script Python cơ bản, nối API có sẵn.              | `feature/easy-code-and-ui`(`web_caregiver/`, `configs/`, `train_data/scripts/`)                                                                  |
| **Tuấn Anh**        | **Research & Tổng hợp Tài liệu (`.docx`):** Tìm kiếm tài liệu trên mạng liên quan đến dự án, phân tích tính năng/phong cách phù hợp, tổng hợp báo cáo NCKH. | **No Code (Không viết code):** Chuyên nghiên cứu, viết báo cáo Word (`.docx`), tổng hợp yêu cầu & số liệu. | `docs/research-and-report`(`docs/`, file `.docx` báo cáo & tài liệu nghiên cứu)                                                              |

---

## 2. Danh sách Nhiệm vụ Chi tiết (Tích chọn khi hoàn thành)

### A. Đức Huy — Code Khó (Machine Learning & Core System)

**1. Thị giác & Định hướng trong nhà (`code/map_vision/`):**

- [ ] Nạp và chạy thực tế `MediaPipe ObjectDetector` trong `drift_detector.py` (nhận diện đồ vật, hướng Trái/Giữa/Phải).
- [ ] Tích hợp `Depth-Anything-V2-Small` (Metric Depth Indoor) trong `depth_estimator.py` (cắt vùng lõi 30–40% bbox, tính trung vị, hiệu chuẩn Pinhole).
- [ ] Bổ sung logic **Cảnh báo Rung (Haptic) / âm thanh bíp tăng dần** khi vật cản dưới ngưỡng nguy hiểm (`< 1.0–1.5m`) thay vì chỉ đọc câu TTS dài.
- [ ] Hoàn thiện thuật toán định vị vị trí người đứng trong phòng từ $\ge 2$ mốc cố định trong `localizer.py` (Trilateration).

**2. Nhận diện Thuốc & Tiền VNĐ (`code/medicine_ocr/` & module mới):**

- [ ] Tích hợp `PaddleOCR` đọc hộp/đơn thuốc tiếng Việt trong `ocr_engine.py`.
- [ ] Huấn luyện Lớp 2 (phân loại ảnh hộp/vỉ thuốc quen thuộc) trong `medicine_checker.py`.
- [ ] Nối Lớp 3 (Fallback External Vision API qua biến môi trường `.env`) khi độ tự tin local thấp.
- [ ] Xây dựng & huấn luyện mô hình **Nhận diện mệnh giá Tiền VNĐ** (`MobileNet` / `EfficientNet` + kiểm tra chữ số mệnh giá).

**3. Theo dõi Lối sống & Cảm biến thời gian thực (`code/lifestyle_tracker/`, `code/api/`):**

- [ ] Hoàn thiện bộ lọc nhiễu đếm bước chân & phát hiện va đập té ngã từ gia tốc điện thoại (`step_counter.py`).
- [ ] Huấn luyện và tinh chỉnh mô hình `PyOD` (`IForest` / `LOF`) trên dữ liệu 30 ngày để giảm báo động giả (`activity_monitor.py`).
- [ ] Hoàn thiện WebSocket `/ws/sensors` và `/ws/camera` trong `code/api/server.py` nhận luồng trực tiếp từ điện thoại.

**4. Giọng nói & Smart SOS (`code/voice_io/`, `code/sos_engine/`):**

- [ ] Tích hợp `faster-whisper` (`int8` CPU) nhận diện giọng nói tiếng Việt & bắt từ khóa SOS (`stt_engine.py`).
- [ ] Hoàn thiện luồng đếm ngược xác minh 15–30s và gửi cảnh báo thật qua HTTP/Push (`smart_sos.py`, `notifier.py`).
- [ ] Tổng hợp bảng chỉ số đánh giá (Precision, Recall, F1-Score, độ trễ) gửi Tuấn Anh đưa vào báo cáo.

---

### B. Huyphan — Code Phần Dễ (Web UI Người Giám Hộ, Config & Script Phụ trợ)

**1. Giao diện Web Thống kê Người Giám Hộ (`web_caregiver/`):**

- [X] Tinh chỉnh giao diện, bố cục, màu sắc, độ tương phản trên máy tính và điện thoại (`web_caregiver/index.html`, `styles.css`).
- [ ] Hoàn thiện `web_caregiver/app.js` nối API thật của Đức Huy (`/api/v1/caregiver/dashboard`, `/api/v1/lifestyle/log`, `/api/v1/medicine/scan`, `/api/v1/medicine/remind`, `/api/v1/sos/*`).
- [ ] Bổ sung bộ lọc nhật ký cảnh báo (theo mức độ An toàn / Cảnh báo / Khẩn cấp) và hiển thị trực quan trên giao diện.

**2. Cấu hình mẫu & Script Python cơ bản (`configs/`, `train_data/scripts/`):**

- [ ] Cập nhật danh sách thuốc, lịch uống và hồ sơ mẫu trong `configs/medical_profile_sample.json` và `configs/indoor_map_sample.json` theo tài liệu của Tuấn Anh.
- [ ] Viết script Python cơ bản trong `train_data/scripts/` để sinh dữ liệu CSV lịch sử lối sống giả lập 30 ngày (cho Đức Huy train `PyOD`).
- [ ] Viết script kiểm tra định dạng ảnh/nhãn đầu vào (tên file, đuôi ảnh, file nhãn không bị rỗng) trong `train_data/scripts/`.
- [ ] Bổ sung danh sách từ khóa Regex đơn giản (tên thuốc VN phổ biến, từ khóa HSD) trong `ocr_engine.py` và câu lệnh mẫu trong `stt_engine.py`.

**3. Kiểm thử giao diện & luồng cơ bản (QA):**

- [ ] Chạy test toàn bộ 4 nút giả lập trên `web_caregiver/` ở cả Chế độ Demo Local và khi bật `FastAPI`.
- [ ] Kiểm tra lỗi hiển thị / lỗi API và ghi nhận danh sách bug gửi Đức Huy xử lý.
- [ ] Chụp ảnh màn hình giao diện Dashboard hoàn chỉnh gửi Tuấn Anh chèn vào báo cáo `.docx`.

---

### C. Tuấn Anh — Research & Tổng hợp Tài liệu (`.docx`, No Code)

**1. Nghiên cứu tài liệu trên mạng liên quan đến dự án:**

- [ ] **Chốt đề xuất đổi tên dự án gấp** (tránh trùng chuẩn quốc tế `Wayfindr` và bao quát cả Thuốc + Lối sống + SOS, ví dụ `SightCare` / `AnTamAI` / `SafeSight`).
- [ ] Tìm kiếm 5–10 bài báo khoa học, đề tài NCKH hoặc app tương tự hỗ trợ người khiếm thị (Seeing AI, Google Lookout, Be My Eyes) để đối chiếu tính mới (~50–60% khác biệt ở Thuốc cá nhân hóa + Lifestyle PyOD + Smart SOS).
- [ ] Nghiên cứu các bộ dataset mở uy tín theo `docs/03_du_lieu_va_nguon_train_data.md` (VAIPE, UCI HAR, WISDM, SisFall, Common Voice, NYU Depth V2).
- [ ] Thu thập và phân loại ảnh hộp thuốc VN phổ biến, ảnh phòng/đồ vật và **ảnh tiền polymer VNĐ (10k–500k)** vào đúng thư mục `train_data/raw/` (chỉ lưu local, không đẩy ảnh cá nhân lên GitHub).

**2. Tổng hợp yêu cầu Tính năng & Phong cách thiết kế (gửi Đức Huy & Huyphan):**

- [ ] Đề xuất **phong cách giao tiếp giọng nói (TTS/STT)** ngắn gọn, thân thiện cho người cao tuổi/khiếm thị + lập danh sách câu lệnh mẫu chuẩn.
- [ ] Đề xuất **phong cách UI Dashboard Người giám hộ** (màu sắc dễ nhìn, thứ tự ưu tiên chỉ số, quy trình xử lý khi có Smart SOS) để Huyphan chỉnh giao diện.

**3. Soạn thảo Báo cáo NCKH & Tài liệu Word (`.docx`):**

- [ ] Viết phần Mở đầu, Lý do chọn đề tài và Tổng quan nghiên cứu vào file `.docx`.
- [ ] Viết phần Đặc tả 5 phân hệ (Định hướng & Cảnh báo rung, Thuốc OCR, Lối sống, Smart SOS, Tiền VNĐ), Kiến trúc tổng thể (kèm các sơ đồ từ `docs/diagrams/`) và Luồng kết nối Điện thoại $\leftrightarrow$ WebSocket.
- [ ] Đồng bộ lại file Word cũ `y_tuong_vide_coding.docx` theo nội dung mới nhất của `y_tuong_vide_coding_chi_tiet.md`.
- [ ] Tổng hợp bảng số liệu thực nghiệm (từ Đức Huy) và ảnh chụp giao diện (từ Huyphan) vào báo cáo `.docx` hoàn chỉnh.
- [ ] Ghi biên bản họp/trao đổi định kỳ tại `docs/chat_logs/` và cập nhật phần mô tả trong `README.md`.

---

## 3. Lộ trình Kiểm tra Theo Tuần

### Tuần 1: Chốt khung, Tài liệu nền & Giao diện

- [ ] **Đức Huy:** Chạy ổn định `FastAPI` + WebSocket `/ws/sensors`, `/ws/camera` nhận dữ liệu từ điện thoại.
- [ ] **Huyphan:** Hoàn thiện giao diện `web_caregiver/` + viết script sinh CSV lối sống 30 ngày.
- [ ] **Tuấn Anh:** Xong phần Tổng quan tài liệu trên mạng, chốt bộ câu lệnh giọng nói + phong cách UI, thu thập 50–100 ảnh hộp thuốc VN.

### Tuần 2: Tích hợp AI thật & Kết nối API

- [ ] **Đức Huy:** Nạp `MediaPipe`, `Depth-Anything-V2`, `PaddleOCR`, `faster-whisper`; train `PyOD` trên CSV của Huyphan.
- [ ] **Huyphan:** Nối `web_caregiver/` với API thật của Đức Huy; bổ sung regex tên thuốc VN & cập nhật `configs/*_sample.json`.
- [ ] **Tuấn Anh:** Hoàn thành phần Lý thuyết & Đặc tả 5 phân hệ trong file báo cáo `.docx`.

### Tuần 3: Đánh giá, Demo & Nộp Báo cáo NCKH

- [ ] **Đức Huy:** Tinh chỉnh ngưỡng giảm báo động giả (F1-Score), tối ưu độ trễ WebSocket.
- [ ] **Huyphan:** Test toàn bộ kịch bản Demo trên trình duyệt & điện thoại, gửi ảnh màn hình cho Tuấn Anh.
- [ ] **Tuấn Anh:** Hoàn thiện file báo cáo `.docx` (đầy đủ số liệu + hình ảnh) và chuẩn bị slide thuyết trình.

---

## 4. Nguyên tắc Phối hợp Bắt buộc (Tránh xung đột)

1. **Không push thẳng lên `main`**: Mỗi người làm trên nhánh riêng; Đức Huy review trước khi merge vào `main`.
2. **Phân tách vùng làm việc rõ ràng**:
   - Đức Huy: `code/map_vision/`, `code/lifestyle_tracker/`, `code/sos_engine/`, `code/api/`, `code/medicine_ocr/medicine_checker.py`.
   - Huyphan: `web_caregiver/`, `configs/`, `train_data/scripts/`.
   - Tuấn Anh: Tài liệu `.docx`, `docs/chat_logs/`, `train_data/raw/` (chỉ lưu local, không đẩy ảnh cá nhân lên GitHub).
3. **Tuân thủ `quy_tac_lam_viec.md`**: Không commit dữ liệu thật/API key; luôn ghi `docs/CHANGELOG_CODE.md` và chạy `tree /F /A > tree.txt` khi thêm/xóa file.
