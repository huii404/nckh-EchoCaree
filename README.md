# nckh-EchoCaree — Dự án Hỗ trợ Đời sống & Lối sống An toàn cho Người Khiếm thị

> **Tên chính thức:** **`nckh-EchoCaree`** (bao quát trọn vẹn các mảng Thị giác, An toàn Thuốc, Tài chính VNĐ, Theo dõi Lối sống, Bộ não Điều phối Ngữ cảnh & Smart SOS).
>
> **Trạng thái hiện tại: Prototype tích hợp các core mã nguồn mở; mức độ kiểm chứng khác nhau giữa các phân hệ.**
> Có trọng số model và bộ kiểm thử phần mềm, nhưng dữ liệu huấn luyện/đánh giá hiện vẫn có dữ liệu tổng hợp, nhiễu hoặc lỗi; kết quả test tự động không chứng minh độ chính xác ngoài thực tế

### Chạy Web PC và Web Điện thoại cùng lúc (Windows)

Từ PowerShell tại thư mục dự án, chạy một lệnh:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\start_web.ps1
```

Script tự chạy không cần nhập xác nhận: khởi động FastAPI bằng `.venv\Scripts\python.exe -m uvicorn`, sau đó tạo tunnel, mở Dashboard PC và in link `/phone` cho điện thoại. Quét QR trong tab Camera AI hoặc mở link điện thoại trực tiếp. Mặc định script nạp `configs/indoor_map_floorplan_sample.json` (sơ đồ tổng hợp chỉ để demo, không dùng dẫn đường); chọn map đo thực bằng `-IndoorMapPath "configs/indoor_map.json"`. Nếu cổng yêu cầu đã bận, script tự tìm cổng trống kế tiếp để khởi chạy backend mới với map đã chọn, không dừng backend đang chạy. Cần có `cloudflared` trong PATH hoặc `cloudflared.exe` trong `tools/`, cùng `.venv` đã cài các gói trong `code/requirements.txt`. Nhấn `Ctrl+C` để dừng tunnel và backend do script khởi chạy.

Script cũng in địa chỉ local `http://127.0.0.1:8000/` chỉ dùng trên PC. Điện thoại dùng link HTTPS được in ra để trình duyệt cấp quyền camera/vị trí. **Quick Tunnel công khai ứng dụng cho bất kỳ ai có URL**; chỉ dùng dữ liệu mẫu, không nhập hồ sơ thật.

SOS tự leo thang sau thời gian xác minh ngay cả khi Dashboard không mở. Webhook chỉ được gửi khi `CAREGIVER_WEBHOOK_URL` trỏ tới dịch vụ nhận POST thực; để trống nếu không có. Gửi email SMTP chỉ bật khi `.env` có `ECHOCAREE_ENV=local`, `SOS_EMAIL_ENABLED=true`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM` và thông tin đăng nhập nếu máy chủ yêu cầu. Email người nhận lấy từ liên hệ khẩn cấp trong hồ sơ. Mẫu cấu hình ở [.env.example](.env.example); không ghi mật khẩu thật vào repo. Trạng thái webhook/email được ghi riêng trong cảnh báo và log; chưa có email thực nào được gửi khi kiểm thử.

---

## 1. Bảng Trạng thái Các Phân hệ Hiện tại

| Phân hệ                                                                        | Trạng thái hiện tại                                                         | Mô hình / Công nghệ lõi đã nạp                                                                                                            | Phạm vi đang chạy thực tế & Benchmark                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| :------------------------------------------------------------------------------- | :------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Định hướng, Khoảng cách & Cảnh báo (`code/map_vision/`)**   | **Prototype; cần kiểm chứng theo thiết bị**                          | MediaPipe, Depth-Anything-V2-Small và các bộ định vị/cảnh báo trong code                                                                  | Có luồng nhận diện vật thể, ước lượng độ sâu và tham chiếu map JSON; kết quả phụ thuộc model, cấu hình, camera và điều kiện thực tế.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **2. Thuốc (`code/medicine_ocr/`)**                                     | **Prototype; kết quả OCR cần xác nhận**                              | PaddleOCR và bộ phân loại bao bì                                                                                                             | Hỗ trợ trích xuất/kiểm tra thông tin ảnh; không thay thế xác nhận trên nhãn thuốc hoặc tư vấn chuyên môn.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **3. Tiền VNĐ (`code/vnd_currency/`)**                                 | **Prototype; cần kiểm thử thực tế**                                  | Bộ phân loại ảnh và OCR                                                                                                                      | Có logic nhận diện mệnh giá/cộng tiền; độ chính xác thực tế chưa được xác lập bằng kiểm thử độc lập.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| **4. Theo dõi lối sống (`code/lifestyle_tracker/`)**                  | **Nhánh mở rộng; chưa thuộc luồng demo chính**                     | Bộ lọc cảm biến, phát hiện ngã và PyOD                                                                                                    | Có mã nguồn thử nghiệm; chưa nên xem các chỉ số mô phỏng là hiệu năng thực tế.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **5. SOS & Giọng nói (`code/sos_engine/`, `code/voice_io/`)**        | **Prototype; cần kiểm tra theo cấu hình**                             | STT, phân loại ý định và webhook                                                                                                            | Có các thành phần nhận lệnh/cảnh báo; tích hợp, thiết bị và kênh gửi cần được xác minh trước khi trình diễn.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **6. Điều phối ngữ cảnh & TTS (`code/context_brain/`)**             | **Prototype; kiểm thử phần mềm không xác nhận an toàn thực tế** | State machine và hàng đợi ưu tiên âm thanh                                                                                                 | Điều phối một số luồng theo ngữ cảnh; phạm vi phụ thuộc triển khai từng module.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **7. Backend & Web Người giám hộ (`code/api/`, `web_caregiver/`)** | **Prototype demo một người dùng**                                     | FastAPI + WebSockets (`/ws/phone_stream`, `/ws/dashboard_feed`, `/ws/caregiver`, `/ws/camera`, `/ws/sensors`) + SQLite (`auth_db.py`) | Dashboard 4 tab responsive; minimap dùng sơ đồ nhà JSON với tường cố định, vị trí khởi đầu và bước chân/hướng điện thoại để ước lượng chấm di chuyển, chặn bước xuyên tường và cảnh báo va chạm. Map demo là số liệu tổng hợp và vị trí này chỉ là dead reckoning, có sai số tích lũy; cần đo map và hiệu chuẩn hướng/bước trên thiết bị thật trước khi dùng để dẫn đường. Camera/YOLO nhận diện vật trong ảnh riêng. Luồng preview chỉ giữ một lượt gửi để tránh dồn frame. `/ws/phone_stream` chỉ cấp một điện thoại trong một backend process. |

Minimap khởi động với `configs/indoor_map_floorplan_sample.json` nếu không cấu hình map khác. Trong tab **Camera AI**, tải mẫu JSON hoặc CSV, chỉnh kích thước nhà, tường, cửa và nội thất theo [hướng dẫn sơ đồ](web_caregiver/map_guide.html), rồi **Nạp sơ đồ JSON/CSV**. CSV có khung cột cố định cho người dùng bảng tính; server kiểm tra và lưu thành JSON tại `train_data/raw/lifestyle_logs/indoor_map_uploaded.json`. Map nhỏ cuộn theo vị trí ước lượng từ điện thoại; không còn nút di chuyển thử. `tools/start_web.ps1` có thể chọn map khác qua `-IndoorMapPath`. Dashboard PC chỉ hiển thị cảnh báo, không phát bíp/voice; âm thanh hướng dẫn ở web điện thoại.

---

## 2. Hướng dẫn Chạy & Kiểm thử Nhanh

Tài liệu thiết kế web chia theo phạm vi ở [docs/promt_web/](./docs/promt_web/). Hồ sơ nghiên cứu và hiện vật model được tổng hợp tại [docs/nghien_cuu/](./docs/nghien_cuu/); benchmark lịch sử cần đọc kèm giới hạn dữ liệu và môi trường.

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
*(Nếu chưa chạy server backend, có thể xem giao diện ở chế độ Offline Demo bằng `python -m http.server 8080 -d web_caregiver`, giao diện sẽ gắn nhãn rõ trạng thái mất kết nối.)*

---

## 3. Giới hạn Bảo mật & Phạm vi Demo

- Phiên bản hiện tại chỉ phục vụ **nghiên cứu & demo trên mạng cục bộ (`127.0.0.1`)**.
- API đã có xác thực phiên cục bộ qua SQLite (`/api/v1/auth/*`), nhưng chưa có JWT/OAuth/HTTPS mức production; tuyệt đối **không** nạp hồ sơ y tế thật của bệnh nhân hoặc mở port trực tiếp ra Internet công khai.
  Hai model tiền và thuốc cũ vẫn được dùng. Các dataset nhập thêm và tập train gộp đã được dọn để giải phóng dung lượng; xem [hướng dẫn dữ liệu](train_data/README.md).
