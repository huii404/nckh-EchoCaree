# Prompt 06 — QA, tiếp cận và bàn giao

Đọc Prompt 00. Lập checklist desktop, tablet, Android; chỉ chạy kiểm tra phù hợp môi trường.

- Server tắt/reconnect, camera PC session bận, quyền camera trên dashboard hoặc cảm biến chuyển động trên mobile bị từ chối, insecure context, API SpeechRecognition không có, tab nền/quay lại.
- Xác nhận `/phone` không gọi camera/micro/GPS; dashboard PC preview camera local và gửi frame mới nhất tới `/ws/dashboard_camera`.
- Voice wake word, lệnh tìm, ồn, lặp, TTS đang nói, camera tắt, WS chưa sẵn sàng, hủy.
- Map JSON/CSV hợp lệ/sai/quá lớn; giữ map cũ khi lỗi.
- Form hồ sơ/liên hệ/lịch nhắc, email sai, API lỗi.
- SOS demo/live không lẫn; email/webhook hiển thị trạng thái chính xác.
- Bàn phím, screen reader, focus, zoom 200%, tương phản, reduced-motion.

Ghi PASS/FAIL/BLOCKED, thiết bị/trình duyệt, file đổi và giới hạn. Không gọi static check là test thiết bị; không suy ra độ chính xác y tế từ UI.
