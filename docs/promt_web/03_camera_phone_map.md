# Prompt 03 — Camera dashboard và cảm biến mobile

Đọc Prompt 00. Đối chiếu `dashboard_camera.js`, `phone_client.html`, `phone_client.js`, `phone_feed.js`, `server.py`, `indoor_navigation.py`, `map_converter.py` và sơ đồ 05.

- Camera chạy trên dashboard máy tính. Chỉ mở sau thao tác bấm; preview hiển thị tại chỗ; khi tắt phải dừng MediaStream tracks và timer.
- Gửi frame mới nhất tới `/ws/dashboard_camera`; giữ nhịp/kích thước giới hạn và bỏ frame khi socket có backlog. Backend không echo binary preview về dashboard.
- Kết quả AI/HUD, YOLO, thuốc, tiền và tìm vật thuộc dashboard/backend; giữ nguyên các tính năng này khi thay đổi client.
- Camera và nhận dạng giọng nói tiếng Việt tự bật khi mở tab Camera AI; chỉ dùng nút để tắt/bật lại camera hoặc micro. Nhận lệnh tìm liên tục, ánh xạ synonym như “người/person/people” đúng lớp model, phát kết quả bằng `vi-VN`, chống đọc lặp; báo rõ khi Web Speech API không có hoặc không cấp quyền.
- Phone `/phone` chỉ có UI số bước và gia tốc; không thêm camera, micro, GPS, heading, orientation hoặc tính năng khác.
- Phone xin quyền cảm biến theo hành động người dùng khi trình duyệt yêu cầu; gửi gia tốc hợp lệ tới `/ws/sensors`. Backend vẫn là nguồn số bước dùng trên dashboard và chạy logic SOS hiện có.
- Dashboard hiển thị thời điểm/nguồn cảm biến; không coi số bước/gia tốc đơn lẻ là bằng chứng chắc chắn về vị trí hoặc an toàn.
- Minimap, map upload UI và các API dashboard gắn với minimap đã bị gỡ. Không thêm lại nếu chưa có yêu cầu mới.
- Dashboard PC gửi camera qua `/ws/dashboard_camera`; mobile chỉ gửi gia tốc qua `/ws/sensors`. Không phục hồi route camera phone cũ nếu không có yêu cầu kiến trúc mới.
