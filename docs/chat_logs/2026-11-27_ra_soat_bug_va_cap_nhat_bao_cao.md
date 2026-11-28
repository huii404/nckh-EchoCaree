# Rà soát bug và cập nhật hồi quy

- **Thời gian:** 2026-11-27 (Asia/Saigon).
- **Đã làm:** Sửa các lỗi production trong server, map/lifestyle, vision/OCR, dataset cache và benchmark; chuẩn hóa regression tests, sửa test assertions còn giữ kỳ vọng lỗi cũ. Quality/vision/lifestyle/frontend đạt 35/35; server/geo class tests đạt 10 pass, 1 skip.
- **Tiếp nối 2026-11-28:** Thêm QR mở `/phone` trên dashboard; chẩn đoán lỗi iPhone qua HTTP LAN do `navigator.mediaDevices` không có trong secure context và thêm hướng dẫn HTTPS cùng regression test.
- **Yêu cầu tiếp nối:** Gỡ các mode riêng để phone luôn chạy auto; bật `watchPosition` tự động, lưu/gửi lại tọa độ gần nhất khi socket reconnect; `/phone` trả `no-store`. Tìm thấy `tools/cloudflared.exe` (Cloudflare Tunnel); Quick Tunnel công khai app cho người có URL nên chưa bật.
- **HTTPS tunnel:** Người dùng đã xác nhận camera hoạt động qua URL HTTPS Quick Tunnel. Tạo helper `tools/start_phone_tunnel.ps1` để tự chạy server khi cần, in link HTTPS, yêu cầu xác nhận public và dừng các tiến trình do helper khởi động khi Ctrl+C; cập nhật hướng dẫn vận hành.
- **Giới hạn kiểm chứng:** Một số ca server HTTP/worker treo trong sandbox; DLL C++ cũ hơn source nên test native skip. Chưa đo lại benchmark; không khẳng định hiệu năng hoặc toàn bộ suite pass.
- **Tài liệu:** Cập nhật README, tài liệu kỹ thuật, sơ đồ kiến trúc và `tests/bao_cao_ra_soat.md`. Các thay đổi còn local, chưa commit/push.
