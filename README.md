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

### Hướng dẫn cấu hình email SOS (Gmail)

1. Sao chép `.env.example` thành `.env` ở thư mục gốc. `.env` đã được Git bỏ qua; không commit hoặc gửi file này.
2. Bật **Xác minh 2 bước** cho tài khoản Google gửi thư, sau đó mở [Mật khẩu ứng dụng](https://myaccount.google.com/apppasswords), tạo mật khẩu cho ứng dụng (ví dụ `EchoCaree`). Nếu Google không hiện mục này, tài khoản hoặc chính sách quản trị có thể không hỗ trợ.
3. Điền cấu hình sau vào `.env`:

   ```dotenv
   ECHOCAREE_ENV=local
   SOS_EMAIL_ENABLED=true
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_USER=your_sender@gmail.com
   SMTP_PASSWORD=your_google_app_password
   SMTP_FROM=your_sender@gmail.com
   SMTP_USE_SSL=false
   ```

   `SMTP_PASSWORD` là Mật khẩu ứng dụng Google, không phải mật khẩu đăng nhập. `SMTP_FROM` nên bằng `SMTP_USER`. Cổng 587 dùng STARTTLS; nếu chọn SSL, dùng cổng 465 và `SMTP_USE_SSL=true`.
4. Khởi động lại backend. Trong **Hồ sơ → Liên hệ khẩn cấp**, nhập email người nhận; email tài khoản không tự động làm email liên hệ.
5. Sau khi báo trước cho người nhận, thử SOS tới hộp thư bạn kiểm soát. Trạng thái `sent` nghĩa là máy chủ SMTP nhận thư; kiểm tra thêm Inbox/Spam. `skipped_disabled`, `blocked_demo`, `skipped_unconfigured`, `failed` lần lượt nghĩa là đang tắt, bị chặn ở demo, thiếu cấu hình/địa chỉ nhận, hoặc gửi lỗi.

`ECHOCAREE_ENV=local` và `SOS_EMAIL_ENABLED=true` cho phép gửi SOS thật tới các liên hệ đã lưu. Không bật trên demo dùng chung; hiện chưa có nút gửi thử SMTP riêng.

### Setup email SOS bằng Gmail

1. Sao chép `.env.example` thành `.env` ở thư mục gốc dự án. File `.env` bị Git bỏ qua; không commit hoặc gửi file này cho người khác.
2. Trên tài khoản Google gửi thư, bật **Xác minh 2 bước**, rồi vào [Mật khẩu ứng dụng](https://myaccount.google.com/apppasswords), tạo mật khẩu mới (ví dụ đặt tên `EchoCaree`). Nếu Google không hiện mục này, tài khoản/chính sách quản trị có thể không hỗ trợ.
3. Đặt các biến trong `.env` như sau:

   ```dotenv
   ECHOCAREE_ENV=local
   SOS_EMAIL_ENABLED=true
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_USER=your_sender@gmail.com
   SMTP_PASSWORD=your_google_app_password
   SMTP_FROM=your_sender@gmail.com
   SMTP_USE_SSL=false
   ```

   Dùng Mật khẩu ứng dụng Google ở `SMTP_PASSWORD`, không dùng mật khẩu đăng nhập Gmail. `SMTP_FROM` nên bằng `SMTP_USER`. Cổng 587 dùng STARTTLS; nếu dùng Gmail SSL thay vào đó, chọn cổng 465 và `SMTP_USE_SSL=true`.
4. Khởi động lại backend để nạp `.env`. Trong **Hồ sơ → Liên hệ khẩn cấp**, thêm email nhận. Email đăng ký tài khoản không tự thay cho email của liên hệ khẩn cấp.
5. Kiểm tra trạng thái `email` trong cảnh báo/log sau một lần SOS thử có kiểm soát tới hộp thư bạn sở hữu. `sent` nghĩa là SMTP server đã nhận thư; vẫn cần xác nhận thư tới inbox/spam. `skipped_disabled`, `blocked_demo`, `skipped_unconfigured` hoặc `failed` lần lượt báo tắt, chế độ demo, thiếu cấu hình/recipient hoặc lỗi gửi.

Không bật cấu hình này trên môi trường demo dùng chung: `ECHOCAREE_ENV=local` cùng `SOS_EMAIL_ENABLED=true` cho phép SOS gửi thư thật tới các contact đã lưu. Không có nút gửi thử SMTP riêng; dùng trigger SOS thử một cách có kiểm soát và báo trước cho người nhận.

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

Minimap khởi động với `configs/indoor_map_floorplan_sample.json` nếu không cấu hình map khác. Trong tab **Camera AI**, mở **Cấu hình sơ đồ nhà**, tải mẫu JSON hoặc CSV, chỉnh kích thước nhà, tường, cửa và nội thất theo [hướng dẫn sơ đồ](web_caregiver/map_guide.html), rồi **Nạp sơ đồ JSON/CSV**. CSV có khung cột cố định cho người dùng bảng tính; server kiểm tra và lưu thành JSON tại `train_data/raw/lifestyle_logs/indoor_map_uploaded.json`. Map nhỏ cuộn theo vị trí ước lượng từ điện thoại; không còn nút di chuyển thử. `tools/start_web.ps1` có thể chọn map khác qua `-IndoorMapPath`. Dashboard PC chỉ hiển thị cảnh báo, không phát bíp/voice; âm thanh hướng dẫn ở web điện thoại.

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

Trang `/phone` dùng Web Speech API: xanh dương khi chờ, xanh lá khi trình duyệt báo có tiếng nói hoặc đang xử lý. Bộ đếm bước mobile xác nhận chuỗi ít nhất ba đỉnh gia tốc có nhịp trước khi cộng; đây là ước lượng, cần kiểm thử và hiệu chỉnh trên thiết bị thực. Chạy `node tests/phone_step_detector.test.js` để thử các trường hợp mô phỏng.

Dashboard tập trung cảnh báo tại **Tổng quan**; log WebSocket nằm trong **Hồ sơ & Cài đặt → Chẩn đoán hệ thống**. Cấu hình sơ đồ trong **Camera AI** được thu gọn và có thể mở khi cần.

Tổng quan hiển thị tình trạng theo dõi, bước chân ước tính, độ mới của luồng camera và thông tin thuốc; danh sách cảnh báo có thể cuộn. Số bước là ước lượng cảm biến và không tự chứng minh sinh hoạt bình thường.

Tìm vật trên `/phone`: nói “Tìm chai nước”, hệ thống hướng dẫn lia camera khi chưa thấy, báo chưa chắc khi tín hiệu yếu hoặc chưa ổn định, và giữ ghim sau hai lần phát hiện liên tiếp. Khi mất dấu, ghim giữ tối đa 2 giây trước khi tìm lại; âm báo và lời nhắc được giới hạn lặp. Người dùng nói “dừng tìm” hoặc “tìm thấy rồi” để kết thúc; khoảng cách không được dùng để tự kết luận đã tới vật. Phản hồi dựa trên ảnh và chưa chứng minh độ chính xác thực tế; không dùng thay gậy dẫn đường. Kiểm thử: `.venv\Scripts\python.exe -m unittest discover -s tests -p test_phone_object_search.py` và `node tests/phone_search_feedback.test.js`.
