# Biên bản: Nâng cấp dashboard caregiver

**Ngày:** 23/11/2026  
**Thực hiện:** Codex theo yêu cầu của nhóm

## Mục tiêu

Làm dashboard dễ đọc và tạo cảm giác rõ ràng hơn cho người giám hộ trước buổi demo 30/11, không mở rộng backend hay thêm phân hệ mới.

## Thay đổi

- Màn hình Tổng quan đưa cảnh báo cần chú ý lên trước vị trí GPS.
- Nhãn kết nối phân biệt dữ liệu mô phỏng với dữ liệu đang nhận và nêu nguồn cập nhật API/WebSocket; khi mất kết nối hiển thị trạng thái lỗi.
- Banner SOS nêu thời điểm bắt đầu và trạng thái; ẩn các nút xác nhận/leo thang sau khi đã leo thang.
- Tab “Nhật ký & Test” đổi thành “Nhật ký & Demo”; phần công cụ ghi rõ các nút là mô phỏng, không phải sự kiện thật.
- Cập nhật mô tả tương ứng trong README, tài liệu ý tưởng và sơ đồ UI.

## Phạm vi chưa thay đổi

Dashboard vẫn là prototype demo. Cảnh báo caregiver realtime phụ thuộc backend/WebSocket và việc gửi webhook còn phụ thuộc endpoint được cấu hình. Thay đổi này chưa bổ sung import Excel cho map hoặc xác nhận nhận cảnh báo từ người giám hộ.
