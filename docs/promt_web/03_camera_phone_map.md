# Prompt 03 — Camera, phone client và map

Đọc Prompt 00. Đối chiếu `phone_client.html`, `phone_feed.js`, `server.py`, `indoor_navigation.py`, `map_converter.py`, sơ đồ 05.

- Phone báo trạng thái WebSocket, phiên chờ, camera/micro/GPS permission, streaming và voice search.
- Camera cần quyền/tương tác trình duyệt. Web Speech API có thể không hỗ trợ hoặc cần gesture; có hướng dẫn chạm và không giả vờ đang nghe.
- Voice search có wake word/câu lệnh, lọc nhiễu/rỗng/lặp, chống nghe TTS, timeout/cancel và lỗi gửi lệnh. Không gửi trước khi phone session được chấp nhận.
- Gửi frame mới nhất, không xếp hàng ảnh cũ. Dừng camera phải dừng track/timer.
- Map lấy từ file nạp/đo; ghi rõ map sample và dead reckoning. Không gọi vị trí bước chân là chính xác.
- Validate JSON/CSV, báo lỗi cụ thể, giữ map cũ khi file mới sai; không lộ path nội bộ.
- HUD đánh dấu ảnh cũ/mới, không để box cũ dính lên frame mới.

Marker chuyển nhẹ nhưng dừng khi tab ẩn hoặc dữ liệu cũ; hỗ trợ reduced-motion và không gây chóng mặt.
