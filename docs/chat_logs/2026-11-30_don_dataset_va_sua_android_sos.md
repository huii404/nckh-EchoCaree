# 2026-11-30 — Dọn dataset, sửa Android và SOS

- Đã xóa dataset nguồn nhập thêm, tập YOLO gộp, checkpoint và script train gộp để giải phóng ổ; giữ hai model tiền/thuốc cũ và dữ liệu `raw` có trước.
- Sửa QR không hiện URL localhost/HTTP cho Android; script web dùng Python từ `.venv` và HTTPS tunnel.
- Thêm SMTP SOS tùy chọn, trạng thái webhook/email riêng, tự leo thang khi hết thời gian xác minh, log và ACK sự kiện va chạm.
- Kiểm tra tĩnh và mock SMTP; chưa gửi email thật hoặc thử trên Android thật.
