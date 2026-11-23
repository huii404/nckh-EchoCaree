# KẾ HOẠCH PHÂN CÔNG CÔNG VIỆC NHÓM (3 THÀNH VIÊN)

Tài liệu này phân chia chi tiết vai trò, danh sách nhiệm vụ dạng **checkbox (`- [ ]`)** để từng thành viên tự tích hoàn thành, và lộ trình phối hợp giữa **Đức Huy (Lead ML & Core)**, **Huyphan (Code phần dễ & UI)** và **Tuấn Anh (Research & Tài liệu `.docx`, No Code)** theo đúng nội quy tại [quy_tac_lam_viec.md](./quy_tac_lam_viec.md).

---

## 1. Bảng Phân vai Tổng quan

| Thành viên | Thế mạnh & Vai trò chính | Mức độ code đảm nhận | Nhánh Git / Thư mục phụ trách |
| :--- | :--- | :--- | :--- |
| **Đức Huy (Lead)** | **AI / Machine Learning & Kiến trúc Core:** Xây dựng, huấn luyện, tối ưu mô hình ML, bộ não điều phối State Machine, xử lý luồng thời gian thực (WebSocket) và tích hợp hệ thống. | **Khó / Chuyên sâu:** Computer Vision, Depth, OCR+ML, PyOD, STT, Backend FastAPI/WebSocket, Context Brain, Smart SOS. | `feature/ml-core-*` (`code/context_brain/`, `code/map_vision/`, `code/lifestyle_tracker/`, `code/sos_engine/`, `code/api/`, `code/medicine_ocr/`, `code/vnd_currency/`) |
| **Huyphan** | **Code phần dễ (Frontend Web & Script phụ trợ):** Hoàn thiện giao diện Dashboard Người giám hộ, cấu hình mẫu, script kiểm tra dataset & kiểm thử giao diện. | **Dễ / Cơ bản:** HTML/CSS/JS (`web_caregiver/`), JSON config, script Python cơ bản, nối WebSocket & API. | `feature/easy-code-and-ui` (`web_caregiver/`, `configs/`, `train_data/scripts/`) |
| **Tuấn Anh** | **Research & Tổng hợp Tài liệu (`.docx`):** Khảo sát sản phẩm/nghiên cứu đối chiếu tính mới, tổng hợp báo cáo NCKH, thu thập ảnh mẫu thực tế và soạn thảo tài liệu. | **No Code (Không viết code):** Chuyên nghiên cứu, viết báo cáo Word (`.docx`), tổng hợp yêu cầu & số liệu thực nghiệm. | `docs/research-and-report` (`docs/`, file `.docx` báo cáo & tài liệu nghiên cứu) |

---

## 2. Danh sách Nhiệm vụ Chi tiết (Tích chọn khi hoàn thành)

### A. Đức Huy — Code Khó (Machine Learning & Core System)

**1. Thị giác & Định hướng trong nhà (`code/map_vision/`):**
- [X] Nạp và chạy thực tế `MediaPipe ObjectDetector` trong `drift_detector.py` (nhận diện đồ vật, hướng Trái/Giữa/Phải).
- [X] Tích hợp `Depth-Anything-V2-Small` (Metric Depth Indoor) trong `depth_estimator.py` (cắt vùng lõi 30–40% bbox, tính trung vị, hiệu chuẩn Pinhole).
- [X] Bổ sung logic **Cảnh báo Rung (Haptic) / âm thanh bíp tăng dần** khi vật cản dưới ngưỡng nguy hiểm (`< 1.0–1.5m`) thay vì chỉ đọc câu TTS dài.
- [X] Hoàn thiện thuật toán định vị vị trí người đứng trong phòng từ $\ge 2$ mốc cố định trong `localizer.py` (Trilateration).

**2. Nhận diện Thuốc & Tiền VNĐ (`code/medicine_ocr/` & `code/vnd_currency/`):**
- [X] Tích hợp `PaddleOCR` đọc hộp/đơn thuốc tiếng Việt trong `ocr_engine.py`.
- [X] Huấn luyện Lớp 2 (phân loại ảnh bao bì hộp/vỉ thuốc quen thuộc) trong `medicine_checker.py`.
- [X] Nối Lớp 3 (Fallback External Vision API qua biến môi trường `.env`) khi độ tự tin local thấp.
- [X] Xây dựng cơ chế an toàn: trả `NEEDS_VERIFICATION` khi thiếu hạn dùng hoặc ảnh mờ, không khẳng định an toàn bừa bãi.
- [X] Xây dựng & huấn luyện mô hình **Nhận diện mệnh giá Tiền VNĐ** (`MobileNet` + kiểm tra chữ số mệnh giá OCR, hỗ trợ cộng tổng tiền đa tờ).

**3. Bộ não Điều phối Ngữ cảnh & Audio Priority Queue (`code/context_brain/`, `code/voice_io/`):**
- [X] Xây dựng `ContextAwareCoordinator` quản lý State Machine 6 pha (`IDLE`, `GUIDANCE`, `MEDICINE`, `MONEY`, `DANGER`, `EMERGENCY_SOS`).
- [X] Xây dựng `FastSceneGatekeeper` phát hiện nhanh đặc trưng ảnh và lệnh giọng nói để chuyển trạng thái tức thời.
- [X] Tích hợp hàng đợi âm thanh `Priority Audio Queue` (`EMERGENCY` > `OBSTACLE` > `INFO`) với Cooldown 3s và Preemption ngắt lời ngay lập tức khi nguy hiểm.

**4. Theo dõi Lối sống & Cảm biến thời gian thực (`code/lifestyle_tracker/`, `code/api/`):**
- [X] Hoàn thiện bộ lọc nhiễu đếm bước chân & phát hiện va đập té ngã từ gia tốc điện thoại (`step_counter.py`).
- [X] Huấn luyện và tinh chỉnh mô hình `PyOD` (`IForest` / `LOF`) trên dữ liệu 30 ngày (`activity_monitor.py`). *(Ghi chú: Giữ mã nguồn, hoãn khỏi kịch bản demo 30/11).*
- [X] Hoàn thiện WebSocket `/ws/sensors` và `/ws/camera` trong `code/api/server.py` nhận luồng trực tiếp từ điện thoại/webcam.

**5. Giọng nói & Smart SOS (`code/voice_io/`, `code/sos_engine/`):**
- [X] Tích hợp `faster-whisper` (`int8` CPU) / `PhoWhisper` nhận diện giọng nói tiếng Việt & bắt từ khóa SOS (`stt_engine.py`).
- [X] Hoàn thiện luồng đếm ngược xác minh 15–30s và gửi cảnh báo qua HTTP Webhook (`smart_sos.py`, `notifier.py`).
- [X] Xây dựng bộ test toàn diện 96 tests tự động kiểm tra tính toàn vẹn hệ thống (`test_*.py`).

---

### B. Huyphan — Code Phần Dễ (Web UI Người Giám Hộ, Config & Script Phụ trợ)

**1. Giao diện Web Thống kê Người Giám Hộ (`web_caregiver/`):**
- [X] Tinh chỉnh giao diện, bố cục, màu sắc, độ tương phản trên máy tính và điện thoại (`web_caregiver/index.html`, `styles.css`).
- [X] Hoàn thiện `web_caregiver/app.js` nối WebSocket và API thật (`/api/v1/caregiver/dashboard`, `/ws/caregiver`, `/ws/camera`, `/ws/sensors`).
- [X] Tích hợp Telemetry HUD realtime trên tab Camera AI (hiển thị State, FPS, Latency ms, danh sách nhãn nhận diện).
- [X] Bổ sung nhãn phân biệt rõ ràng giữa kết nối thiết bị thật (`LIVE DEVICE`) và dữ liệu mô phỏng diễn tập (`DEMO DATA`).

**2. Cấu hình mẫu & Script Python kiểm tra (`configs/`, `train_data/scripts/`):**
- [X] Cập nhật danh sách thuốc, lịch uống và hồ sơ mẫu trong `configs/medical_profile_sample.json` và `configs/indoor_map_sample.json`.
- [X] Viết script sinh dữ liệu CSV lối sống 30 ngày (`generate_30d_lifestyle_csv`).
- [X] Viết script kiểm tra toàn vẹn dataset `validate_datasets.py` (kiểm tra phân bố class, số lượng ảnh, tỷ lệ split).

**3. Kiểm thử giao diện & luồng demo (QA):**
- [X] Chạy test toàn bộ các tab và nút chức năng trên `web_caregiver/` ở cả chế độ Offline Demo và Online FastAPI.
- [ ] Chuẩn bị tập ảnh mẫu demo (3–5 ảnh tốt, 2 ảnh khó/mờ để test luồng từ chối) cho ngày tổng duyệt.

---

### C. Tuấn Anh — Research & Tổng hợp Tài liệu (`.docx`, No Code)

**1. Nghiên cứu tài liệu đối chiếu & tính mới:**
- [X] Đã chốt tên chính thức dự án: **`nckh-EchoCaree`**.
- [X] Hoàn thành báo cáo sơ bộ đánh giá trùng lặp và định hướng đổi mới ([docs/bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md](./docs/bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md)): đối chiếu Seeing AI, Google Lookout, Be My Eyes, Naviblind, WeWALK.
- [X] Nghiên cứu các nguồn dataset mở uy tín (VAIPE, COCO, OpenFDA, NYU Depth V2).
- [X] Thu thập bộ ảnh vỉ/hộp thuốc thực tế tại Việt Nam và tiền polymer VNĐ (10k–500k) lưu trong `train_data/raw/`.

**2. Soạn thảo Báo cáo NCKH & Tài liệu Word (`.docx`):**
- [X] Đồng bộ tài liệu kỹ thuật tổng hợp [y_tuong_vide_coding_chi_tiet.md](./y_tuong_vide_coding_chi_tiet.md) và hệ thống 7 sơ đồ Mermaid.
- [ ] Cập nhật file Word `y_tuong_vide_coding.docx` và hồ sơ dự thi `Mau1_HoSoMoTa_BangA.docx` theo đúng phạm vi prototype tích hợp (không nhận vơ tự phát minh model nền, nêu rõ điểm nhấn ở logic điều phối và bản đồ nhà).
- [ ] Ghi biên bản họp/trao đổi định kỳ tại `docs/chat_logs/` và cập nhật tiến độ vào `README.md`.

---

## 3. Lộ trình Tuần Cuối Chuẩn bị cho Demo 30/11/2026 (Chốt Cứng)

| Ngày | Trọng tâm | Nhiệm vụ bắt buộc |
| :--- | :--- | :--- |
| **23/11 (D-7)** | **Kiểm kê & Đóng băng phạm vi** | Chốt 4 luồng demo (Vật cản có map nhà, Thuốc OCR, Tiền VNĐ, TTS & Dashboard); đóng băng không thêm tính năng mới. |
| **24/11 (D-6)** | **Chuẩn bị Dữ liệu & Map JSON** | Làm sạch tập ảnh demo (ảnh nét, ảnh mờ, ảnh lỗi); hoàn thiện file JSON kích thước phòng và mốc cố định cho phòng demo. |
| **25/11 (D-5)** | **Tinh chỉnh tham số & Ngưỡng** | Cân chỉnh ngưỡng khoảng cách haptic/bíp (<1.0m), kiểm tra đường truyền WebSocket và lưu checkpoint model ổn định. |
| **26/11 (D-4)** | **Tích hợp End-to-End** | Chạy thử toàn bộ luồng từ Camera $\rightarrow$ State Machine $\rightarrow$ Audio TTS $\rightarrow$ Dashboard Caregiver. |
| **27/11 (D-3)** | **Đóng băng mã nguồn (Code Freeze)** | Sửa dứt điểm lỗi P0/P1; chuẩn bị phần cứng (Laptop demo, webcam ngoài, micro, loa ngoài); tạo bản release dự phòng. |
| **28/11 (D-2)** | **CHỈ KIỂM THỬ (TEST-ONLY)** | Chạy thử nghiệm trên máy thật trong điều kiện ánh sáng thực tế. Tuyệt đối không code, không sửa model. |
| **29/11 (D-1)** | **TỔNG DUYỆT & DỰ PHÒNG** | Diễn tập kịch bản demo trơn tru từ đầu đến cuối; chuẩn bị sẵn video/ảnh chụp backup nếu phần cứng gặp sự cố tại chỗ. |
| **30/11** | **DEMO CHÍNH THỨC** | Trình bày trung thực đúng bản chất prototype tích hợp, nêu bật giá trị quy trình an toàn và bản đồ ngữ cảnh nhà. |

---

## 4. Nguyên tắc Phối hợp Bắt buộc (Tránh xung đột)

1. **Không push trực tiếp lên nhánh `main`**: Làm việc trên nhánh chức năng (`feature/*`, `docs/*`), Đức Huy review kỹ trước khi merge.
2. **Tuân thủ quy chuẩn bảo mật**: Tuyệt đối không commit API key, file `.env` chứa secret thật hoặc dữ liệu ảnh nhạy cảm lên GitHub.
3. **Ghi nhật ký thay đổi**: Mọi sửa đổi tài liệu và mã nguồn phải được ghi lại rõ ràng trong [docs/CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md).
