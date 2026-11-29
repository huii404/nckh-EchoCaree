# Prompt 02 — Dashboard và nhật ký realtime

Đọc Prompt 00. Tập trung Tổng quan, Nhật ký, banner SOS và `app.js`.

- Nối UI đúng nguồn `/api/v1/caregiver/dashboard`, `/api/v1/logs/recent`, `/ws/dashboard_feed` theo code.
- Phân biệt đang kết nối, chờ điện thoại, mất kết nối, dữ liệu cũ/demo và dữ liệu thiết bị.
- KPI có đơn vị, thời điểm, empty state và lỗi tải. Không hiện 0/Bình thường như dữ liệu thật khi API lỗi.
- Nhật ký lọc gọn, timestamp dễ đọc; payload che thông tin nhạy cảm.
- SOS hiển thị VERIFYING/ESCALATED/CANCELLED và từng kênh. Nút hủy/leo thang gọi đúng route, chống gửi lặp.
- Không gửi email/webhook từ frontend. Không hiện gửi thành công nếu backend báo skipped/failed/blocked_demo.
- Giữ giới hạn phone session trên mỗi process; giải thích từ chối và retry phù hợp.

Đồng bộ schema nếu backend đổi. Ghi endpoint đã đối chiếu và luồng chưa kiểm tra vì thiếu server.
