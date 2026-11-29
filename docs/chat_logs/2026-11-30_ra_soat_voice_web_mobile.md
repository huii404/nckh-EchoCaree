# Rà soát voice web mobile — 2026-11-30

Đã khôi phục `nhiem_vu.txt` từ Git HEAD. Mục 4 yêu cầu bỏ nút tìm đồ thụ động, tự nghe khi mở web điện thoại, thêm từ khóa và kiểm tra nhận diện.

Gemini đã nối Web Speech API với `VOICE_SEARCH_OBJECT` và mở rộng bí danh đồ vật phía backend. Các rủi ro đã sửa trong `web_caregiver/phone_client.html`: callback nhận diện cũ có thể xóa phiên mới; lỗi mạng có thể mất backoff; callback TTS cũ có thể mở micro khi giọng mới còn đọc; báo trạng thái tìm liên tục làm micro gần như không nghe; một lần chạm quá sớm có thể bỏ lỡ cơ hội cấp quyền; tìm đồ khi camera tắt không tự mở camera; mở camera khi chưa có phiên máy chủ; lỗi Web Audio có thể cắt TTS. Lệnh camera và hủy ngắn được giới hạn bởi wake word, cửa sổ 8 giây hoặc phiên tìm đang chạy.

Kiểm tra: `node --check` với script nội tuyến từ HTML đạt; 12/12 tình huống parser đạt (wake word, tìm, lọc ồn, câu hội thoại, camera, hủy); `git diff --check` không có lỗi nội dung. Chưa kiểm tra quyền micro/camera, chất lượng nhận dạng tiếng Việt và tác động tiếng ồn trên Android thực. Trình duyệt có thể buộc một lần chạm để cấp quyền micro; lúc đó trang hiện trạng thái và thử lại khi chạm màn hình.

Ngày 2026-11-30: sau phản hồi nghe “đang phát tín hiệu” xen kẽ trạng thái nghe, cập nhật nhãn voice thành 3 trạng thái riêng (nghe, đang đọc, mở lại micro), không để callback `onend` bật recognition trong lúc TTS đã được xếp hàng, và thêm khoảng chờ sau `no-speech`. Trên minimap, mũi tên hiện quay quanh tâm vị trí thay vì quay cả marker; nhãn giải thích rõ đó là la bàn điện thoại. Bước chân vẫn được chiếu theo compass heading, nên xoay máy lệch hướng thân người có thể làm vị trí ước lượng trông như đổi hướng; chưa thay phép đo dead-reckoning vì cần xác nhận giả định mang điện thoại và thử thiết bị.

Ngày 2026-11-30: hiển thị pill micro xanh lá khi recognition đang nghe; TTS có trạng thái riêng màu xanh dương. Tìm kiếm tự kết thúc khi engine báo đã tới trong 0,8 m, phát `SEARCH_ARRIVED` để tắt UI client. Thêm Web Audio earcon tổng hợp cho bắt đầu tìm, rẽ trái/phải, va chạm, SOS và tới nơi. Chưa nghe thử trên thiết bị thật; ngưỡng khoảng cách phụ thuộc ước lượng từ bbox.
