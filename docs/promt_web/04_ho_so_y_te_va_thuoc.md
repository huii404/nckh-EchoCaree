# Prompt 04 — Hồ sơ, liên hệ và thuốc

Đọc Prompt 00. Đối chiếu routes trong `server.py`, schema SQLite `auth_db.py`, biểu mẫu `index.html`, handlers `app.js`.

- Phân biệt dữ liệu đã lưu với nội dung đang sửa; validate client để tiện dụng, server vẫn là nơi quyết định.
- Email liên hệ khẩn cấp là địa chỉ nhận; gửi thư còn cần SMTP server-side và SOS được kích hoạt.
- Không hiển thị SMTP_USER/PASSWORD, token hoặc secrets trong giao diện.
- Lịch thuốc dùng HH:MM, báo trạng thái lưu/lỗi, hỗ trợ sửa/xóa và timezone/server behavior.
- OCR là gợi ý cần kiểm tra; không khẳng định tên/liều/tương tác/hạn dùng chính xác nếu pipeline chưa xác nhận.
- Không đưa hồ sơ y tế vào URL, analytics hoặc console. Gắn label, autofill đúng, báo lỗi form accessible.
- Không thêm hồ sơ bệnh nhân mẫu vào runtime; fixture cần ghi rõ là tổng hợp.
