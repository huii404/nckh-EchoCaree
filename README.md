# nckh-EchoCaree — Dự án Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị

> **Tên chính thức:** **`nckh-EchoCaree`** (bao quát trọn vẹn các mảng Thị giác, An toàn Thuốc, Tài chính VNĐ, Theo dõi Lối sống, Bộ não Điều phối Ngữ cảnh & Smart SOS).
>
> **Trạng thái hiện tại: Prototype tích hợp các core mã nguồn mở; mức độ kiểm chứng khác nhau giữa các phân hệ.**
> Có trọng số model và bộ kiểm thử phần mềm, nhưng dữ liệu huấn luyện/đánh giá hiện vẫn có dữ liệu tổng hợp, nhiễu hoặc lỗi; kết quả test tự động không chứng minh độ chính xác ngoài thực tế. Xem [phạm vi demo 30/11](./docs/diagrams/06_pham_vi_demo_30_11.md) và [báo cáo sơ bộ](./docs/bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md).

> Rà soát camera/nhận diện ngày 23/11: [báo cáo lỗi logic, overlay và dữ liệu](./docs/bao_cao_phan_tich_loi_camera_nhan_dien_2026-11-23.md). Báo cáo là phân tích tĩnh; chưa xác nhận benchmark trên camera thật.

---

## 1. Bảng Trạng thái Các Phân hệ Hiện tại

| Phân hệ                                                                                                                    | Trạng thái hiện tại                  | Mô hình / Công nghệ lõi đã nạp                                                                                        | Phạm vi đang chạy thực tế & Benchmark                                                                                                                                                                                                                                                                                                    |
| :--------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Định hướng, Khoảng cách & Cảnh báo Rung (`code/map_vision/`)**                                          | **Đã hoàn thiện & kiểm thử** | `YOLOv8-OIV7` / `MediaPipe ObjectDetector` + `Depth-Anything-V2-Small` (Metric Depth)                                   | Nhận diện 80–600 lớp vật cản (YOLO & MediaPipe fallback), ước lượng độ sâu mét vùng lõi với hiệu chuẩn Pinhole, định vị mốc Trilateration đa điểm, phát tín hiệu rung Haptic & bíp tăng dần khi vật cản `< 1.0–1.5m`.                                                                                    |
| **2. Nhận diện Thuốc 3 Lớp (`code/medicine_ocr/`)**                                                              | **Đã hoàn thiện & kiểm thử** | `PaddleOCR` + `VietOCR` + `MobileLiteDW` (`medicine_box_classifier.pth`) + Vision API Fallback (Gemini 2.0/2.5 Flash) | Đọc tên thuốc, liều dùng, HSD đầy đủ ngày/tháng/năm; phân loại bao bì vỉ nhôm Alu-Alu / vỉ nhựa PVC 3D (đạt Macro F1 = 1.0 trên tập kiểm định heldout mô phỏng bao bì VN); đối chiếu dị ứng tức thời; tích hợp chuẩn taxonomy 108 dược phẩm VAIPE (VinUni/VinIF).                                  |
| **3. Nhận diện Tiền Polymer VNĐ (`code/vnd_currency/`)**                                                         | **Đã hoàn thiện & kiểm thử** | MobileNet CNN (`vnd_currency_mobilenet.pth`) + PaddleOCR/VietOCR kiểm chứng chữ số                                      | Phân loại chuẩn xác 6 mệnh giá polymer (10k, 20k, 50k, 100k, 200k, 500k VNĐ) trên tập kiểm thử nội bộ, đối chiếu chữ số OCR và tính năng cộng tổng tiền đa tờ (`sum_notes`).                                                                                                                                      |
| **4. Theo dõi Lối sống (`code/lifestyle_tracker/`)**                                                              | **Đã hoàn thiện & kiểm thử** | Lọc nhiễu EMA + Phát hiện ngã 2 pha + `PyOD` IForest/LOF (`lifestyle_pyod.pkl`)                                      | Đếm bước/km khử rung tay; phát hiện va đập té ngã kèm bất động; phân tích chuỗi sinh hoạt 30 ngày qua IForest & LOF phát hiện bất thường lối sống (F1 = 0.9348) kèm lọc trạng thái đang sạc pin.                                                                                                             |
| **5. Smart SOS & Giọng nói (`code/sos_engine/`, `voice_io/`)**                                                   | **Đã hoàn thiện & kiểm thử** | `PhoWhisper` CT2 / `faster-whisper` (int8 CPU) + Bộ phân loại ý định + Webhook Notifier                             | Nhận diện giọng nói tiếng Việt offline, phân loại ý định khẩn cấp (F1 = 0.95), đếm ngược xác minh 15–30s chống báo động giả, phát còi hú và gửi cảnh báo HTTP Webhook có cơ chế retry tự động.                                                                                                           |
| **6. Bộ não Điều phối Ngữ cảnh & TTS Đa ưu tiên (`code/context_brain/`, `code/voice_io/tts_engine.py`)** | **Đã hoàn thiện & kiểm thử** | State Machine (IDLE, GUIDANCE, MEDICINE, MONEY, DANGER, EMERGENCY_SOS) + Fast Scene Gatekeeper                                | Máy trạng thái thông minh phân luồng xử lý thị giác theo ngữ cảnh thực tế; hàng đợi âm thanh Priority Audio Queue (EMERGENCY > OBSTACLE > INFO) kèm cơ chế Cooldown 3s và Preemption ngắt lời tức thì khi gặp nguy hiểm.                                                                                          |
| **7. Backend & Web Người giám hộ (`code/api/`, `web_caregiver/`)**                                             | **Prototype demo**                 | FastAPI + WebSockets (`/ws/sensors`, `/ws/camera`, `/ws/caregiver`)                                                     | Dashboard 5 tab responsive; Tổng quan ưu tiên cảnh báo và vị trí gần nhất, nhãn kết nối phân biệt dữ liệu mô phỏng/dữ liệu đang nhận, banner SOS hiển thị trạng thái xác minh và tab Camera hỗ trợ demo vật cản/thuốc/tiền VNĐ. Tab Nhật ký & Demo ghi rõ nút giả lập không phải sự kiện thật. |

---

## 2. Hướng dẫn Chạy & Kiểm thử Nhanh

### Chạy Pipeline khung & Bộ Kiểm thử Toàn diện (96 Tests)

```powershell
python code/main_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
```

### Chạy Backend FastAPI + Web Dashboard Người Giám Hộ (Demo Local)

```powershell
uvicorn api.server:app --app-dir code --host 127.0.0.1 --port 8000 --reload
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8000/`.
*(Nếu chưa chạy server backend, có thể xem giao diện ở chế độ Offline Demo bằng `python -m http.server 8080 -d web_caregiver`, giao diện sẽ gắn nhãn rõ trạng thái mất kết nối).*

---

## 3. Cấu trúc Thư mục Chính & Tài liệu

- `code/`: Mã nguồn Python Core (`main_pipeline.py`, `context_brain/`, `api/`, `map_vision/`, `medicine_ocr/`, `lifestyle_tracker/`, `voice_io/`, `sos_engine/`, `evaluation/`).
- `web_caregiver/`: Giao diện Web Dashboard cho Người giám hộ (`index.html`, `styles.css`, `app.js`).
- `configs/`: Cấu hình mẫu (`medical_profile_sample.json`, `indoor_map_sample.json`).
- `train_data/`: Cấu trúc dữ liệu huấn luyện và script kiểm định `train_data/scripts/validate_datasets.py` (xem chi tiết tại [docs/03_du_lieu_va_nguon_train_data.md](./docs/03_du_lieu_va_nguon_train_data.md)).
- `docs/`: Sơ đồ Mermaid (`docs/diagrams/`), review 6 repo core (`docs/repo_reviews/`), nhật ký code ([CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md)) và biên bản trao đổi (`docs/chat_logs/`).
- [plan.md](./plan.md): Phân công nhiệm vụ nhóm 3 thành viên (Đức Huy, Huyphan, Tuấn Anh).
- [quy_tac_lam_viec.md](./quy_tac_lam_viec.md): Nội quy làm việc bắt buộc của dự án.

## 4. Giới hạn Bảo mật & Phạm vi Demo

- Phiên bản hiện tại chỉ phục vụ **nghiên cứu & demo trên mạng cục bộ (`127.0.0.1`)**.
- API hiện chưa có cơ chế đăng nhập/phân quyền (JWT/OAuth); tuyệt đối **không** nạp hồ sơ y tế thật của bệnh nhân hoặc mở port trực tiếp ra Internet công khai.
