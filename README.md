# nckh-EchoCaree — Dự án Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị

> **Tên chính thức:** **`nckh-EchoCaree`** (đã chính thức đổi tên, bao quát trọn vẹn các mảng Thị giác, An toàn Thuốc, Tài chính VNĐ, Theo dõi Lối sống & Smart SOS).
>
> **Trạng thái hiện tại: Đã hoàn thiện toàn bộ 5 Phân hệ ML Core & Pipeline Thực nghiệm (Sẵn sàng chạy Benchmark & Demo).**
> Toàn bộ 4 mô hình Machine Learning cốt lõi (`models/*.pth`, `*.tflite`, `*.pkl`) đã được huấn luyện, tích hợp và vượt qua 100% bộ kiểm thử tự động (64/64 tests PASSED).

---

## 1. Bảng Trạng thái Các Phân hệ Hiện tại

| Phân hệ | Trạng thái hiện tại | Mô hình / Công nghệ lõi đã nạp | Phạm vi đang chạy thực tế & Benchmark |
| :--- | :--- | :--- | :--- |
| **1. Định hướng, Khoảng cách & Cảnh báo Rung (`code/map_vision/`)** | **Đã hoàn thiện & kiểm thử** | `YOLOv8-OIV7` / `MediaPipe ObjectDetector` + `Depth-Anything-V2-Small` (Metric Depth) | Nhận diện 80–600 lớp vật cản (YOLO & MediaPipe fallback), ước lượng độ sâu mét vùng lõi với hiệu chuẩn Pinhole, định vị mốc Trilateration đa điểm, phát tín hiệu rung Haptic & bíp tăng dần khi vật cản `< 1.0–1.5m`. |
| **2. Nhận diện Thuốc 3 Lớp (`code/medicine_ocr/`)** | **Đã hoàn thiện & kiểm thử** | `PaddleOCR` + `VietOCR` + `MobileLiteDW` (`medicine_box_classifier.pth`) + Vision API Fallback (Gemini 2.0/2.5 Flash) | Đọc tên thuốc, liều dùng, HSD đầy đủ ngày/tháng/năm; phân loại bao bì vỉ nhôm Alu-Alu / vỉ nhựa PVC 3D đạt **100% Test Accuracy (Macro F1 = 1.0)**; đối chiếu dị ứng tức thời; tích hợp chuẩn taxonomy VAIPE (VinUni/VinIF). |
| **3. Nhận diện Tiền Polymer VNĐ (`code/vnd_currency/`)** | **Đã hoàn thiện & kiểm thử** | MobileNet CNN (`vnd_currency_mobilenet.pth`) + PaddleOCR/VietOCR kiểm chứng chữ số | Phân loại chuẩn xác 6 mệnh giá polymer (10k, 20k, 50k, 100k, 200k, 500k VNĐ) đạt **100% Test Accuracy**, đối chiếu chữ số OCR và tính năng cộng tổng tiền đa tờ (`sum_notes`). |
| **4. Theo dõi Lối sống (`code/lifestyle_tracker/`)** | **Đã hoàn thiện & kiểm thử** | Lọc nhiễu EMA + Phát hiện ngã 2 pha + `PyOD` IForest/LOF (`lifestyle_pyod.pkl`) | Đếm bước/km khử rung tay; phát hiện va đập té ngã kèm bất động; phân tích chuỗi sinh hoạt 30 ngày qua IForest & LOF phát hiện bất thường lối sống (F1 = 0.9348) kèm lọc trạng thái đang sạc pin. |
| **5. Smart SOS & Giọng nói (`code/sos_engine/`, `voice_io/`)** | **Đã hoàn thiện & kiểm thử** | `PhoWhisper` CT2 / `faster-whisper` (int8 CPU) + Bộ phân loại ý định + Webhook Notifier | Nhận diện giọng nói tiếng Việt offline, phân loại ý định khẩn cấp (F1 = 0.95), đếm ngược xác minh 15–30s chống báo động giả, phát còi hú và gửi cảnh báo HTTP Webhook có cơ chế retry tự động. |
| **6. Backend & Web Người giám hộ (`code/api/`, `web_caregiver/`)** | **Đã hoàn thiện & kiểm thử** | FastAPI + WebSockets (`/ws/sensors`, `/ws/camera`, `/ws/caregiver`) | Dashboard 5 tab responsive (Tổng quan, Lối sống, Thuốc, Camera AI, Nhật ký & Test), cập nhật realtime trạng thái té ngã, bước chân, vị trí định vị trong nhà và tab Camera kiểm thử trực quan thuốc/vật thể/tiền VNĐ. |

---

## 2. Hướng dẫn Chạy & Kiểm thử Nhanh

### Chạy Pipeline khung & Bộ Unit Test (Không cần cài thư viện nặng)

```powershell
python code/main_pipeline.py
python -m unittest discover -s code -p "test_*.py" -v
```

### Chạy Backend FastAPI + Web Dashboard Người Giám Hộ (Demo Local)

```powershell
pip install fastapi uvicorn
uvicorn api.server:app --app-dir code --host 127.0.0.1 --port 8000 --reload
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8000/`.
*(Nếu chưa cài `fastapi`, có thể xem giao diện ở chế độ Offline Demo bằng `python -m http.server 8080 -d web_caregiver`, giao diện sẽ gắn nhãn rõ trạng thái mất kết nối).*

---

## 3. Cấu trúc Thư mục Chính & Tài liệu

- `code/`: Mã nguồn Python Core (`main_pipeline.py`, `api/`, `map_vision/`, `medicine_ocr/`, `lifestyle_tracker/`, `voice_io/`, `sos_engine/`, `test_skeleton.py`).
- `web_caregiver/`: Giao diện Web Dashboard cho Người giám hộ (`index.html`, `styles.css`, `app.js`).
- `configs/`: Cấu hình mẫu (`medical_profile_sample.json`, `indoor_map_sample.json`).
- `train_data/`: Cấu trúc dữ liệu huấn luyện và script kiểm định `train_data/scripts/validate_datasets.py` (xem hướng dẫn nguồn uy tín tại [docs/03_du_lieu_va_nguon_train_data.md](./docs/03_du_lieu_va_nguon_train_data.md)).
- `docs/`: Sơ đồ Mermaid (`docs/diagrams/`), review 6 repo core (`docs/repo_reviews/`), nhật ký code ([CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md)) và biên bản trao đổi (`docs/chat_logs/`).
- [plan.md](./plan.md): Phân công nhiệm vụ nhóm 3 thành viên (Đức Huy, Huyphan, Tuấn Anh).
- [quy_tac_lam_viec.md](./quy_tac_lam_viec.md): Nội quy làm việc bắt buộc của dự án.

## 4. Giới hạn Bảo mật & Phạm vi Demo

- Phiên bản hiện tại chỉ phục vụ **nghiên cứu & demo trên mạng cục bộ (`127.0.0.1`)**.
- API hiện chưa có cơ chế đăng nhập/phân quyền (JWT/OAuth); tuyệt đối **không** nạp hồ sơ y tế thật của bệnh nhân hoặc mở port trực tiếp ra Internet công khai.
