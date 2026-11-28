# nckh-EchoCaree — Dự án Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị

> **Tên chính thức:** **`nckh-EchoCaree`** (bao quát trọn vẹn các mảng Thị giác, An toàn Thuốc, Tài chính VNĐ, Theo dõi Lối sống, Bộ não Điều phối Ngữ cảnh & Smart SOS).
>
> **Trạng thái hiện tại: Prototype tích hợp các core mã nguồn mở; mức độ kiểm chứng khác nhau giữa các phân hệ.**
> Có trọng số model và bộ kiểm thử phần mềm, nhưng dữ liệu huấn luyện/đánh giá hiện vẫn có dữ liệu tổng hợp, nhiễu hoặc lỗi; kết quả test tự động không chứng minh độ chính xác ngoài thực tế. Xem [phạm vi demo 30/11](./docs/diagrams/06_pham_vi_demo_30_11.md) và [báo cáo sơ bộ](./docs/bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md).

> **Rà soát hồi quy 27/11/2026:** Các bộ quality, vision/OCR, lifestyle/map/SOS và frontend đạt 35/35. Nhóm lớp server/geo độc lập đạt 10 pass, 1 skip (kiểm tra native C++ cần rebuild DLL). Hai kiểm tra phụ thuộc khởi động HTTP app và worker loop chưa xác minh do treo trong môi trường sandbox; xem [báo cáo chi tiết](./tests/bao_cao_ra_soat.md). Các thay đổi mã nguồn và tests hiện là working tree, chưa commit.

> Dùng script `tools/start_web.ps1` để khởi động backend và HTTPS tunnel cho cả Dashboard PC lẫn giao diện điện thoại. QR trong tab **Camera AI** mở `/phone` trên cùng địa chỉ HTTPS.

> **Lưu ý camera trên iPhone:** Camera trình duyệt yêu cầu HTTPS (ngoại lệ là `localhost` trên chính thiết bị). Nếu dashboard đang mở qua `http://<IP-LAN>:8000`, Safari sẽ không cung cấp `getUserMedia`; giao diện điện thoại hiện giải thích điều kiện này. Dùng HTTPS trên LAN để bật camera.

> Giao diện điện thoại chạy mode **Tự Động** duy nhất. GPS theo dõi liên tục khi trang mở và quyền vị trí được cấp; cả Camera và Geolocation của trình duyệt cần secure context.

### Chạy Web PC và Web Điện thoại cùng lúc (Windows)

Từ PowerShell tại thư mục dự án, chạy một lệnh:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\start_web.ps1
```

Script tự chạy không cần nhập xác nhận: khởi động FastAPI, thử `uvicorn` trước rồi tự chuyển sang `.venv\Scripts\python.exe -m uvicorn` nếu lệnh đó lỗi hoặc backend không lên; sau đó tạo tunnel, mở Dashboard PC và in link `/phone` cho điện thoại. Quét QR trong tab Camera AI hoặc mở link điện thoại trực tiếp. Cần có `cloudflared` trong PATH hoặc `cloudflared.exe` trong `tools/`, cùng `.venv` đã cài các gói trong `code/requirements.txt`. Nhấn `Ctrl+C` để dừng tunnel và backend do script khởi chạy.

Script cũng in địa chỉ local `http://127.0.0.1:8000/` chỉ dùng trên PC. Điện thoại dùng link HTTPS được in ra để trình duyệt cấp quyền camera/vị trí. **Quick Tunnel công khai ứng dụng cho bất kỳ ai có URL**; chỉ dùng dữ liệu mẫu, không nhập hồ sơ thật.

---

## 1. Bảng Trạng thái Các Phân hệ Hiện tại

| Phân hệ                                                                                                                    | Trạng thái hiện tại                  | Mô hình / Công nghệ lõi đã nạp                                                                                        | Phạm vi đang chạy thực tế & Benchmark                                                                                                                                                                                                                                                                                                    |
| :--------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Định hướng, Khoảng cách & Cảnh báo (`code/map_vision/`)** | **Prototype; cần kiểm chứng theo thiết bị** | MediaPipe, Depth-Anything-V2-Small và các bộ định vị/cảnh báo trong code | Có luồng nhận diện vật thể, ước lượng độ sâu và tham chiếu map JSON; kết quả phụ thuộc model, cấu hình, camera và điều kiện thực tế. |
| **2. Thuốc (`code/medicine_ocr/`)** | **Prototype; kết quả OCR cần xác nhận** | PaddleOCR và bộ phân loại bao bì | Hỗ trợ trích xuất/kiểm tra thông tin ảnh; không thay thế xác nhận trên nhãn thuốc hoặc tư vấn chuyên môn. |
| **3. Tiền VNĐ (`code/vnd_currency/`)** | **Prototype; cần kiểm thử thực tế** | Bộ phân loại ảnh và OCR | Có logic nhận diện mệnh giá/cộng tiền; độ chính xác thực tế chưa được xác lập bằng kiểm thử độc lập. |
| **4. Theo dõi lối sống (`code/lifestyle_tracker/`)** | **Nhánh mở rộng; chưa thuộc luồng demo chính** | Bộ lọc cảm biến, phát hiện ngã và PyOD | Có mã nguồn thử nghiệm; chưa nên xem các chỉ số mô phỏng là hiệu năng thực tế. |
| **5. SOS & Giọng nói (`code/sos_engine/`, `code/voice_io/`)** | **Prototype; cần kiểm tra theo cấu hình** | STT, phân loại ý định và webhook | Có các thành phần nhận lệnh/cảnh báo; tích hợp, thiết bị và kênh gửi cần được xác minh trước khi trình diễn. |
| **6. Điều phối ngữ cảnh & TTS (`code/context_brain/`)** | **Prototype; kiểm thử phần mềm không xác nhận an toàn thực tế** | State machine và hàng đợi ưu tiên âm thanh | Điều phối một số luồng theo ngữ cảnh; phạm vi phụ thuộc triển khai từng module. |
| **7. Backend & Web Người giám hộ (`code/api/`, `web_caregiver/`)**                                             | **Prototype demo**                 | FastAPI + WebSockets (`/ws/sensors`, `/ws/camera`, `/ws/caregiver`) + SQLite (`auth_db.py`)                             | Dashboard 4 tab responsive (Tổng quan, Thuốc & Y tế, Camera AI, Nhật ký & Demo); hỗ trợ đăng nhập phiên SQLite, tự động lấy vị trí GPS trình duyệt qua `POST /api/v1/location`, banner SOS và Camera AI quét chủ động liên tục. Tab Nhật ký & Demo ghi rõ nút giả lập không phải sự kiện thật. |

---

## 2. Hướng dẫn Chạy & Kiểm thử Nhanh

### Chạy Pipeline khung & Bộ Kiểm thử Toàn diện (96 Tests)

```powershell
python code/main_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
```

### Chạy Backend FastAPI + Web Dashboard Người Giám Hộ (Demo Local)

Để chạy đồng thời Dashboard PC và giao diện điện thoại, dùng lệnh `tools/start_web.ps1` ở phần trên. Nếu chỉ cần backend local trên PC:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.server:app --app-dir code --host 127.0.0.1 --port 8000 --reload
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
- API đã có xác thực phiên cục bộ qua SQLite (`/api/v1/auth/*`), nhưng chưa có JWT/OAuth/HTTPS mức production; tuyệt đối **không** nạp hồ sơ y tế thật của bệnh nhân hoặc mở port trực tiếp ra Internet công khai.
