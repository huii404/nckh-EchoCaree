# Prompt 07 — Thiết kế hình ảnh và motion brief

Thiết kế lại giao diện EchoCaree dựa trên code hiện hành. Giữ kiến trúc FastAPI/WebSocket, 5 tab caregiver, trang `/phone`, các trạng thái quyền thiết bị, tìm vật thể bằng tiếng nói, HUD camera, map trong nhà, SOS và hồ sơ thuốc. Đọc Prompt 00–06 để biết ranh giới logic.

## Mục tiêu hình ảnh

- Giao diện hỗ trợ tiếp cận: độ tương phản tốt, chữ tiếng Việt rõ, thứ bậc ưu tiên cảnh báo dễ nhận biết.
- Tổng quan thể hiện sức khỏe kết nối và độ mới dữ liệu trước KPI.
- Camera AI có vùng video rõ, HUD không che chủ thể và mục tiêu chạm lớn.
- Map là thành phần phụ trợ, không được trình bày như định vị chính xác.
- SOS nổi bật nhưng không gây hoảng loạn; trạng thái bằng chữ + biểu tượng + màu.
- Mobile ưu tiên một cột, dùng được khi phóng to và khi có screen reader.

## Motion system

- Token nhanh: 140ms cho hover/focus; 180–220ms cho panel/tab; easing dịu kiểu ease-out.
- Dùng opacity/transform; tránh thay đổi layout lặp theo frame.
- Chuyển tab và mở dialog có enter/exit nhất quán, focus được quản lý.
- Map marker nội suy có giới hạn, tắt theo reduced-motion và khi dữ liệu stale.
- Trạng thái SOS chỉ có một nhấn thị giác ngắn, không pulse vô hạn.
- Skeleton chỉ trong lúc tải; không shimmer liên tục kéo dài.

Tạo proposal cụ thể theo từng màn hình, component và state; sau đó triển khai trong codebase nếu được yêu cầu. Không thêm animation gây nhiễu tín hiệu, trì hoãn cảnh báo, hay che trạng thái thực.
