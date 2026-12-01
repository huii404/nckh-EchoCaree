# Prompt 00 — Bối cảnh dự án và ranh giới triển khai

Bạn là kỹ sư sản phẩm senior. Nâng cấp web EchoCaree trong repository hiện tại, một prototype hỗ trợ người khiếm thị và người chăm sóc. Trước tiên đọc `README.md`, `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`, `code/api/server.py`, `web_caregiver/index.html`, `web_caregiver/styles.css`, `web_caregiver/app.js` và `web_caregiver/phone_client.html`. Code là nguồn sự thật; đánh dấu tài liệu mâu thuẫn để cập nhật.

## Bản đồ logic cần giữ

- FastAPI phục vụ dashboard, hồ sơ, nhắc thuốc, SOS, map JSON/CSV và WebSocket.
- Dashboard caregiver có 5 tab: Tổng quan, Thuốc & Y tế, Camera AI, Nhật ký, Hồ sơ.
- Dashboard PC là client chính: mở camera theo thao tác người dùng, preview local và gửi JPEG tới `/ws/dashboard_camera`; AI kết quả hiển thị tại dashboard.
- Phone client `/phone` chỉ hiển thị số bước và gia tốc, gửi mẫu qua `/ws/sensors`; không có camera/micro/GPS/voice UI.
- Voice search chạy từ dashboard bằng Web Speech API và gửi lệnh qua dashboard feed.
- Vision có các nhánh riêng cho vật cản/đồ vật, tiền VNĐ, OCR/phân loại thuốc. Model tồn tại không chứng minh độ chính xác thực tế.
- Map trong nhà do người dùng nạp JSON/CSV; vị trí là ước lượng có sai số. Map mẫu chỉ phục vụ demo.
- SOS có xác minh/leo thang; kênh thông báo phụ thuộc cấu hình. Chỉ báo “đã gửi” khi server xác nhận gửi thành công.
- SQLite lưu tài khoản, hồ sơ, lịch và liên hệ. Đây là prototype, không tự quảng bá thành dịch vụ production nhiều người dùng.

## Ràng buộc

- Hiển thị trạng thái, lỗi, nguồn dữ liệu và thời điểm cập nhật rõ ràng.
- Hành động quan trọng có trạng thái đang tải, thành công/thất bại và thử lại phù hợp.
- Không bịa dữ liệu, trạng thái an toàn, vị trí chính xác, hiệu năng hay xác nhận AI.
- Giữ endpoint/schema/message type hiện có trừ khi cập nhật frontend, backend và tài liệu giao thức cùng nhau.
- Tôn trọng bàn phím, screen reader, tương phản, vùng chạm lớn và tiếng Việt tự nhiên.
- Không tự chạy camera/micro/GPS khi chưa có sự cho phép cần thiết; có hướng dẫn nếu trình duyệt cần thao tác chạm.
- Không đưa secrets, token, email thật hoặc hồ sơ y tế vào mã nguồn hay log.
- Trước khi sửa, nêu phạm vi và rủi ro tương thích; sau khi sửa, ghi thay đổi và cách xác minh. Không nhận là đã test thiết bị thật nếu chưa làm.

## Hướng hình ảnh

Thiết kế dashboard hỗ trợ tiếp cận: nền dịu, chữ dễ đọc, trạng thái rõ, không dựa riêng vào màu sắc. Chuyển động nhẹ, có `prefers-reduced-motion`; tránh hiệu ứng trang trí gây phân tán.
