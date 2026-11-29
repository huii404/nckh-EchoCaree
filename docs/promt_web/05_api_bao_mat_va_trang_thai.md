# Prompt 05 — API, bảo mật và trạng thái

Đọc Prompt 00. Lập bảng frontend/backend trước khi sửa. Rà soát session, CORS, upload, WebSocket, SOS.

- Ghi route, method, schema, auth và message type đúng theo server.
- Không đặt credential/token vào localStorage nếu code dùng cookie/session; kiểm tra CSRF khi thêm mutation.
- Escape nội dung người dùng/log trước khi render; ưu tiên `textContent`.
- Giới hạn file upload theo size/type/schema; không tin MIME client.
- Không mở tunnel/công khai server tự động; Quick Tunnel có thể truy cập bởi người có URL.
- Hiển thị riêng trạng thái dashboard/WebSocket, webhook, email. Email gửi thật chỉ server-side; contact email tự nó không gửi thư.
- Không log secrets, cookies, hồ sơ y tế đầy đủ hoặc email không cần thiết.
- Cleanup socket/listener/timer để tránh nhân đôi khi reconnect.

Nếu đổi hợp đồng, cập nhật caller, server, giao thức và README liên quan. Không hạ bảo vệ để demo chạy qua.
