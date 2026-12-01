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

Script tự chạy không cần nhập xác nhận: khởi động FastAPI bằng `.venv\Scripts\python.exe -m uvicorn`, tạo tunnel, mở Dashboard PC và in link `/phone` cho điện thoại cảm biến. Tạo caregiver chính một lần trên dashboard; sau đó đăng ký công khai tự khóa. Trên điện thoại, đăng nhập bằng đúng tài khoản caregiver đó. Camera máy tính được bật trực tiếp trong tab Camera AI; điện thoại chỉ gửi bước chân/gia tốc. Quét QR trong dashboard để mở trang cảm biến. Nếu cổng yêu cầu đã bận, script tự tìm cổng trống kế tiếp để khởi chạy backend mới, không dừng backend đang chạy. Cần có `cloudflared` trong PATH hoặc `cloudflared.exe` trong `tools/`, cùng `.venv` đã cài các gói trong `code/requirements.txt`. Nhấn `Ctrl+C` để dừng tunnel và backend do script khởi chạy.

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
| **7. Backend & Web Người giám hộ (`code/api/`, `web_caregiver/`)** | **Prototype demo một người dùng** | FastAPI + WebSockets (`/ws/dashboard_camera`, `/ws/dashboard_feed`, `/ws/caregiver`, `/ws/sensors`) + SQLite (`auth_db.py`) | Dashboard PC là client chính: camera máy tính preview local, gửi JPEG giới hạn nhịp tới AI; YOLO/vision, tìm vật và các tính năng dashboard chạy theo luồng hiện có. Điện thoại mở `/phone` chỉ hiển thị bước chân/gia tốc và gửi mẫu cảm biến. Backend giữ thuốc, tiền, map, SOS, hồ sơ và các API còn lại. |

Minimap và giao diện nạp sơ đồ đã được gỡ khỏi dashboard. Core localizer/map vẫn tồn tại trong pipeline vision để kiểm tra sai lệch ở endpoint camera độc lập. Dashboard PC mở camera và là nơi hiển thị/điều khiển AI; tìm vật bằng giọng nói tiếng Việt và lời hướng dẫn chạy trên dashboard.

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
- API dữ liệu/AI và WebSocket cảm biến/camera yêu cầu session caregiver; đăng ký chỉ dùng bootstrap tài khoản đầu tiên. Đây vẫn là demo, không có bảo vệ production đầy đủ. Quick Tunnel công khai dịch vụ; chỉ dùng dữ liệu mẫu, không nhập hồ sơ y tế thật hoặc mở port Internet trực tiếp.
  Hai model tiền và thuốc cũ vẫn được dùng. Các dataset nhập thêm và tập train gộp đã được dọn để giải phóng dung lượng; xem [hướng dẫn dữ liệu](train_data/README.md).

Trang `/phone` chỉ dùng cảm biến chuyển động để hiển thị số bước và gia tốc; gửi mẫu qua `/ws/sensors`. Camera không chạy trên điện thoại. Dashboard PC mở camera theo thao tác người dùng, preview trực tiếp tại máy và gửi frame tới `/ws/dashboard_camera`; kênh camera yêu cầu session caregiver đã đăng nhập. Backend trả kết quả AI qua dashboard feed và tạm dừng inference camera khi SOS đang xác minh/đã leo thang. Khoảng cách từ camera là ước tính thị giác, chưa phải số đo an toàn đã hiệu chuẩn; bộ đếm mobile cũng cần hiệu chỉnh trên thiết bị thật.

Dashboard tập trung cảnh báo tại **Tổng quan**; log WebSocket nằm trong **Hồ sơ & Cài đặt → Chẩn đoán hệ thống**. Cấu hình sơ đồ trong **Camera AI** được thu gọn và có thể mở khi cần.

Tổng quan hiển thị tình trạng theo dõi, bước chân ước tính, độ mới của luồng camera và thông tin thuốc; danh sách cảnh báo có thể cuộn. Số bước là ước lượng cảm biến và không tự chứng minh sinh hoạt bình thường.

Tìm vật bằng giọng nói được điều khiển từ tab **Camera AI** trên dashboard PC. Tính năng hướng dẫn lia camera, ghim sau hai phát hiện liên tiếp, giữ ghim ngắn khi mất dấu và giới hạn lời nhắc vẫn dùng logic backend hiện có. Phản hồi dựa trên ảnh chưa chứng minh độ chính xác thực tế; không dùng thay gậy dẫn đường. Mobile không có giao diện camera hoặc voice search.
