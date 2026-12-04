# EchoCare

**Hệ thống trợ lý thị giác AI và chăm sóc sức khỏe bằng giọng nói tiếng Việt dành cho người khiếm thị & người giám hộ.**

EchoCare kết hợp thị giác máy tính thời gian thực (YOLOv8n hợp nhất 90 lớp), tương tác giọng nói tiếng Việt rảnh tay và bảng điều khiển giám hộ chạy backend và lưu dữ liệu cục bộ trên **FastAPI + SQLite**; một số dịch vụ cần Internet.

---

## Tổng quan kiến trúc

- **Giao diện người đeo (Camera AI):** Chạy trên trình duyệt (máy tính/thiết bị đeo mô phỏng), thu khung hình gửi về backend qua HTTP, nhận kết quả nhận diện qua HTTP/SSE và phản hồi bằng giọng nói tiếng Việt (Web Speech API / Edge-TTS).
- **Lõi thị giác AI (Vision Pipeline):** Sử dụng mặc định checkpoint `models/echocare_vision/echocare_merged_v2_best.pt` — mô hình **YOLOv8n 90 lớp** gộp 80 lớp COCO thường ngày với 9 mệnh giá tiền Việt Nam (`1k`–`500k`) và lớp thuốc (`pill`), kèm bộ theo dõi (tracker) xác nhận vật thể qua nhiều khung hình.
- **Bảng điều khiển người giám hộ (Dashboard):** Quản lý hồ sơ bệnh nhân, bệnh nền, dị ứng, lịch uống thuốc, lịch nhắc sinh hoạt, thời tiết (Open-Meteo), danh bạ & tìm kiếm cơ sở y tế (Overpass/OpenStreetMap) và nhật ký cảnh báo khẩn cấp qua SMTP.

---

## Tính năng chính

| Nhóm tính năng                                     | Mô tả hoạt động                                                                                                                                                                                                  | Yêu cầu & Ghi chú kỹ thuật                                                                              |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| **Camera AI & Nhận diện 90 lớp**             | Nhận diện đồ vật, người, phương tiện (80 lớp COCO), 9 mệnh giá tiền VND và viên thuốc (`pill`); vẽ khung bao và nhãn trực tiếp trên preview.                                                 | Camera, quyền trình duyệt và checkpoint YOLO. Frame camera không lưu vào SQLite.                      |
| **Cảnh báo vật cản & độ sâu tương đối (thử nghiệm)** | Phân tích vùng hành lang, kích thước box; tùy chọn ghép depth map để gắn nhãn gần/vừa/xa cho detection. | Depth Anything V2 Small phải được cài và bật riêng; depth đơn camera là tương đối, không phải mét, không phải chỉ hướng né và chưa thay thế cảm biến an toàn. |
| **Tìm đồ, Tiền & Thuốc bằng giọng nói** | Ra lệnh tiếng Việt (ví dụ: *“Tìm cái chai”*, *“Tìm tờ 100 nghìn”*, *“Tìm thuốc”*) để nghe vị trí tương đối trái/giữa/phải trong khung hình.                                       | Trình duyệt hỗ trợ Web Speech Recognition (`vi-VN`), quyền mic và camera đang chạy.                |
| **Đọc báo RSS & Nghe Radio/Nhạc**           | Hỗ trợ lệnh *“Đọc báo”*, *“Tin tiếp theo”*, *“Đọc chi tiết”*, *“Mở radio”*.                                                                                                                | Cần Internet. Mic hiện tạm dừng khi audio đang phát; có thể nhấn **Escape** để dừng phát. |
| **Lịch nhắc sinh hoạt & Bộ đếm giờ**     | Ra lệnh *“Đặt giờ nghỉ lúc 3 chiều”* hoặc *“Hẹn giờ 10 phút”* rồi *“Xác nhận”*; hỗ trợ hỏi thời gian còn lại, hoãn và hủy.                                                         | Lưu bền vững trong SQLite theo giờ Việt Nam. Cần giữ dashboard mở để phát lời nhắc đúng hạn. |
| **Cảnh báo khẩn cấp & Nút EC**             | Nói *“Cứu tôi”*, *“Cứu với”*, *“Tôi bị ngã”* để gửi yêu cầu khẩn cấp; nút **Kiểm tra gửi email** gửi email kiểm tra mô phỏng. Yêu cầu khẩn cấp qua voice có thời gian chờ 60 giây. | Cần cấu hình SMTP trong `.env` và email nhận cảnh báo trong hồ sơ **EC**.                   |
| **Hồ sơ y tế & Lịch uống thuốc**          | Lưu thông tin bệnh nền, dị ứng, tiền sử phẫu thuật/nhập viện, danh mục thuốc và xác nhận đã uống theo tài khoản cục bộ.                                                                       | Dữ liệu lưu trong SQLite cục bộ; không thay thế hồ sơ bệnh án chuẩn bệnh viện.                 |
| **Thời tiết & Dịch vụ y tế**               | Hiển thị thời tiết hiện tại + dự báo 3 ngày (Open-Meteo) và tìm tối đa 5 bệnh viện, 5 phòng khám, 5 nhà thuốc gần nhất trong bán kính 10 km (Overpass).                                        | Cần Internet và quyền vị trí (khoảng cách tính theo đường chim bay).                              |

---

## Hướng dẫn cài đặt và chạy cục bộ (Windows)

Mở PowerShell tại thư mục gốc của dự án:

**1. Cài đặt môi trường (chỉ chạy 1 lần đầu, hoặc khi `requirements.txt` thay đổi):**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install httpx edge-tts
```

> `requirements.txt` hiện chưa khai báo trực tiếp `httpx` và `edge-tts`, nhưng backend nhập cả hai khi khởi động; dòng cài bổ sung ở trên là cần thiết khi cài mới. `yt-dlp` là tùy chọn cho nguồn nhạc dự phòng.

**2. Khởi chạy server (dùng cho mỗi lần chạy):**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Truy cập [http://127.0.0.1:8000](http://127.0.0.1:8000), đăng ký tài khoản cục bộ và cấp quyền Camera / Micro khi trình duyệt yêu cầu.

- Kiểm tra trạng thái server & model: `GET /health`
- Tài liệu API tương tác (Swagger): `GET /docs`

> **Lưu ý:** Sau khi chỉnh sửa mã nguồn backend hoặc tệp `.env`, hãy dừng tiến trình Uvicorn hiện tại rồi khởi động lại và tải lại trang.

---

## Cấu hình môi trường (`.env`)

1. Sao chép [tệp cấu hình mẫu](.env.example) thành `.env` tại thư mục gốc.
2. Cấu hình các biến tùy chọn cho model và cơ sở dữ liệu:
   - `ECHOCARE_MODEL_PATH`: Đường dẫn checkpoint YOLO (mặc định ưu tiên `active.txt` -> `models/echocare_vision/echocare_merged_v2_best.pt` -> `yolov8n-coco.pt`).
   - `ECHOCARE_DEVICE`: `cpu` (mặc định) hoặc `0` nếu dùng GPU CUDA.
   - `ECHOCARE_CONFIDENCE` (mặc định `0.35`) và `ECHOCARE_INFERENCE_SIZE` (mặc định `416`).
   - `ECHOCARE_DATABASE_PATH`: Đường dẫn SQLite (mặc định `data/echocare.db`).
3. Cấu hình SMTP để bật cảnh báo khẩn cấp qua email (ví dụ dùng App Password của Gmail):

```dotenv
ECHOCARE_SMTP_HOST=smtp.gmail.com
ECHOCARE_SMTP_PORT=587
ECHOCARE_SMTP_USERNAME=your-account@gmail.com
ECHOCARE_SMTP_PASSWORD=your-app-password
ECHOCARE_SMTP_SENDER=your-account@gmail.com
```

   **Cách lấy `ECHOCARE_SMTP_PASSWORD` (App Password của Gmail):**
   1. Truy cập [Tài khoản Google](https://myaccount.google.com/) → chọn mục **Bảo mật (Security)**.
   2. Bật **Xác minh 2 bước (2-Step Verification)** nếu tài khoản chưa bật (bắt buộc để tạo App Password).
   3. Mở trang [Mật khẩu ứng dụng (App Passwords)](https://myaccount.google.com/apppasswords) (hoặc gõ `Mật khẩu ứng dụng` / `App passwords` vào ô tìm kiếm trong trang Tài khoản Google).
   4. Nhập tên gợi nhớ (ví dụ `EchoCare`) → nhấn **Tạo (Create)**.
   5. Sao chép chuỗi **16 ký tự** được tạo ra (bỏ khoảng trắng nếu có) và điền vào `ECHOCARE_SMTP_PASSWORD` trong `.env` (không dùng mật khẩu đăng nhập Gmail thông thường).

### Bật ước lượng độ sâu tương đối (tùy chọn)

Pipeline mặc định giữ depth tắt để không tăng tải CPU. Để thử, cài PyTorch/torchvision phù hợp phần cứng trước theo [bộ chọn cài đặt PyTorch](https://pytorch.org/get-started/locally/), sau đó cài `requirements-depth.txt`. Tải checkpoint **Small** chính thức từ [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) và đặt tại `models/depth_anything_v2/depth_anything_v2_vits.pth`. Sau đó đặt trong `.env`:

```dotenv
ECHOCARE_DEPTH_ENABLED=true
ECHOCARE_DEPTH_MODEL_PATH=models/depth_anything_v2/depth_anything_v2_vits.pth
ECHOCARE_DEPTH_INTERVAL_FRAMES=3
ECHOCARE_DEPTH_INPUT_SIZE=518
```

Depth chạy mỗi N frame, lấy median trong phần giữa bounding box và gán `near/medium/far` tương đối theo các vật đang thấy trong frame. Trường `distance.value` là giá trị thô của bản đồ depth, `unit=relative_depth`, không biểu thị mét. Nếu thiếu checkpoint/thư viện, tính năng depth chuyển sang unavailable còn nhận diện YOLO tiếp tục chạy. Checkpoint Small upstream Apache-2.0; các biến thể lớn hơn có điều khoản giấy phép khác, cần rà soát trước khi phân phối.

Kiểm tra kết nối bằng nút **Camera AI → Kiểm tra gửi email** và đối chiếu kết quả trong tab **Nhật ký**.

---

## Cấu trúc dự án & Tài liệu liên quan

```text
├── app/                    # Backend FastAPI, vision pipeline, voice intent & SQLite store
├── web/                    # Giao diện Camera AI & Dashboard người giám hộ
├── models/echocare_vision/ # Checkpoint YOLO (yolov8n-coco.pt, echocare_merged_v2_best.pt)
├── runs/                   # Kết quả huấn luyện và đánh giá model 90 lớp
├── tests/                  # Kiểm thử tự động (obstacles, navigation, tracking, reminders)
└── docs/                   # Tài liệu kỹ thuật, benchmark và hồ sơ bàn giao
```

- [Tài liệu kỹ thuật &amp; API](docs/README.md)
- [Benchmark model hợp nhất 90 lớp (`echocare_merged_v2_best.pt`)](docs/benchmark/README.md)
- [Tài liệu mô tả model thị giác](models/echocare_vision/README.md)
- [Báo cáo bàn giao dự án (PDF)](docs/ban_giao_du_an/ban_giao_echocare.pdf)
- [Review kỹ thuật chi tiết](docs/ban_giao_du_an/review_du_an.md)
- [Kịch bản video Review dự án](docs/ban_giao_du_an/kich_ban_tao_video.md)
- [Bộ prompt phát triển tính năng web](docs/ban_giao_du_an/promt_web/README.md)

---

## Hướng dẫn khi quét camera

Khi bật depth, EchoCare so ảnh với khung trước và với ảnh mốc của lần xác nhận hiện tại để phát hiện cả thay đổi tích lũy khi quay chậm. Sau khi ảnh ổn định, hệ thống cần ba lần suy luận depth mới cho cùng kết luận.

Nếu vùng giữa có dấu hiệu vật cản và một bên có ít dấu hiệu hơn, ứng dụng có thể đề nghị kiểm tra rồi xoay camera về bên đó. Để nhắc tiếp tục chậm, vùng giữa còn phải có độ sâu thay đổi đều như mặt sàn và bộ cảnh báo phải ở trạng thái clear. Cảnh báo khẩn được ưu tiên. Lời hướng dẫn bị ngắt khi kết luận đổi và chỉ được ghi nhận khi âm thanh bắt đầu. Hệ thống có thể nhắc lại hướng rẽ sau khi xác nhận lối giữa, quét lại ít nhất một giây hoặc bộ cảnh báo giữ trạng thái clear trong hai giây. Khoảng nghỉ giữa các lời hướng dẫn là 4 giây.

Để Python tìm được mã nguồn Depth Anything V2, clone repo chính thức rồi thêm thư mục gốc của repo đó vào `PYTHONPATH` trước khi chạy Uvicorn. `requirements-depth.txt` cài các thư viện phụ thuộc. Đây là chế độ demo trên ảnh RGB. Độ sâu tương đối và độ ổn định ảnh có thể sai với vật thấp, ánh sáng yếu hoặc chuyển động chậm.

## Log

- Rà soát tài liệu bàn giao, sửa nguồn vị trí thời tiết, phạm vi cảm biến, cách cài phụ thuộc voice và phân biệt báo cáo lịch sử với hiện trạng (`docs/`, `README.md`).

- Tìm người hoặc vật bằng giọng nói: giữ kết quả xuất hiện khi đang đọc lời mở đầu, kết thúc đúng lượt tìm và đọc kết quả một lần. Đổi nhãn thao tác kiểm tra gửi email để phân biệt rõ với cảnh báo thật (`web/`, `app/state.py`, `app/main.py`, `app/alerts.py`).

- Làm rõ giao diện lịch nhắc với mã, thời gian và trạng thái riêng; thẻ thời tiết luôn lấy vị trí trình duyệt thay vì dùng địa điểm cũ dưới nhãn vị trí hiện tại, đồng thời hiển thị sai số ước tính nếu có (`web/`).

- Sửa lỗi SQLite `CHECK(id=1)` làm gửi cảnh báo gia tốc lặp lại thất bại; email thử không thay đổi thời gian chờ của cảnh báo thật, ưu tiên địa chỉ người giám hộ trong hồ sơ. Bổ sung kiểm thử tại `tests/test_acceleration_alert_unittest.py`.

- Sửa luồng đọc báo trong `web/app.js` và `app/main.py`: chia bài dài thành đoạn, giữ mic nghỉ trong hàng đợi, giữ lỗi phát hiển thị và không cắt TTS âm thầm. Bổ sung kiểm thử `tests/test_news_playback.cjs` và cập nhật đặc tả voice.

- Sắp lại luồng audio: báo ghi lịch sử khi đọc xong, nhạc hoặc radio ghi khi nguồn bắt đầu phát, lịch thuốc ghi đã nhắc khi lời đọc bắt đầu. Mic và thời tiết khởi động riêng với camera.

- Sửa phát hiện quay chậm, thêm kiểm tra độ sâu riêng vùng giữa và sửa chống lặp voice. Cập nhật các ca vision theo hợp đồng frame và hành vi tracker khi mất dấu.

- Thêm xác nhận hướng qua nhiều khung depth và dùng chung luồng voice với cảnh báo vật cản.

- Thêm depth monocular tùy chọn bằng Depth Anything V2 Small: mỗi detection có thể nhận nhãn gần/vừa/xa tương đối; depth không ghi đè mức cảnh báo vật cản. Cập nhật cấu hình `.env.example`, `requirements-depth.txt`, README và ghi chú thử nghiệm. Kiểm thử đơn vị bổ sung cho phân loại tương đối; chưa benchmark thời gian thực trên thiết bị đeo.

## Phạm vi thử nghiệm

EchoCare hiện là **bản thử nghiệm nghiên cứu (prototype)**, chưa được kiểm định như thiết bị y tế hay thiết bị hỗ trợ di chuyển an toàn độc lập. Depth monocular tương đối là tùy chọn thử nghiệm, không phải đo chiều sâu mét hay né vật cản. OCR đọc văn bản trên giấy và phân tích sức khỏe bằng AI nâng cao vẫn nằm trong lộ trình nghiên cứu.
