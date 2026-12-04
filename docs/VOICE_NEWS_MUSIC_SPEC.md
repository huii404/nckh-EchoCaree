# Giọng nói, đọc báo và âm thanh

Tài liệu này mô tả luồng đã nối với ứng dụng chính trong `web/app.js`, `app/main.py` và `app/voice/`. Các mô-đun trong `tests/experiments/` vẫn được backend nhập trực tiếp, do đó phải giữ thư mục này khi bàn giao.

## Nhận lệnh và tìm vật

Trình duyệt nhận dạng tiếng Việt bằng Web Speech Recognition và gửi transcript tới `POST /api/v1/voice/command`. Mic cần được cấp quyền, tab hoạt động và trình duyệt hỗ trợ API. Mic tạm nghỉ khi âm thanh đang phát; dùng Escape để dừng. Không giả định có thể nói lệnh khẩn cấp hay lệnh dừng trong lúc mic nghỉ.

Lệnh tìm bắt đầu bằng “tìm”, “tìm giúp tôi”, “hãy tìm” hoặc tiền tố tương đương được khai báo trong `app/voice/intent.py`. Ví dụ “Tìm người”, “Tìm cái chai”. Camera phải chạy; sau khi nhận diện phù hợp, hệ thống phát thông báo vị trí tương đối và kết thúc lượt tìm. Kết quả phụ thuộc model, ánh sáng và khung hình; không suy ra khoảng cách thật.

Các câu khẩn cấp được khớp theo danh sách cố định, ví dụ “Cứu tôi”, “Cứu với”, “Tôi bị ngã”, “Gọi người giám hộ”. Câu ngoài danh sách có thể không kích hoạt. Yêu cầu gửi email qua SMTP tới email người giám hộ, hoặc email tài khoản nếu hồ sơ thiếu; kết quả ghi nhật ký. Một yêu cầu trong 60 giây ngăn lần tiếp theo, kể cả nếu gửi thất bại. Không có xác nhận hộp thư đã nhận.

## Báo và TTS

- “Đọc báo” tìm RSS từ các nguồn được khai báo, chọn bài chưa được ghi nhận đã đọc và trả `speech_text`. Ứng dụng đọc liên tiếp tới hết danh sách; “Đọc chi tiết” lấy nội dung bài gần nhất đã được xác nhận phát xong qua `GET /api/v1/news/article`.
- Các nguồn RSS và miền bài cho phép nằm trong `tests/experiments/news_crawler.py`. Mạng, nguồn báo và cấu trúc trang có thể thay đổi; phần trích xuất có giới hạn và giao diện báo khi rút gọn.
- `GET /api/exp/tts` dùng `edge-tts` để tạo MP3 trực tuyến. Trình duyệt thử giọng tiếng Việt cài trên máy nếu stream lỗi hoặc chậm. Nội dung được chia thành đoạn tối đa 1.000 ký tự; API từ chối trên 3.000 ký tự. Sự kiện phát của trình duyệt không xác nhận người dùng nghe được qua loa.
- Backend ghi lịch sử bài sau khi client xác nhận phát xong; lịch sử, danh sách và bài gần nhất lưu trong bộ nhớ tiến trình, mất khi khởi động lại. RSS cache khoảng 90 giây; danh sách cache và phát phụ thuộc kết nối thực tế.

## Nhạc và radio

“Mở radio”, “Mở nhạc …” chọn radio từ danh sách cấu hình hoặc kết quả iTunes; iTunes thường cung cấp bản nghe thử. Nếu tìm iTunes không có kết quả, có nhánh dự phòng `yt-dlp` nếu được cài và nguồn hoạt động. Không có thư viện nhạc cục bộ hoặc API Jamendo tích hợp trong ứng dụng chính. Trình duyệt và nhà cung cấp có thể chặn hoặc thay đổi nguồn phát.

## Lịch nhắc

Nói “Hẹn giờ 10 phút” hoặc “Nhắc tôi nghỉ lúc 3 giờ chiều mỗi ngày”, rồi “Xác nhận”. Có thể nói “Xong”, “Hoãn 5 phút” hoặc “Hủy lời nhắc số …”. Lịch lưu SQLite; trình duyệt phải mở để kiểm tra hạn và phát lời nhắc. Trạng thái đã bắt đầu phát không chứng minh đã nghe hoặc hoàn thành công việc.
