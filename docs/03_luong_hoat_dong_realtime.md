# Luồng Hoạt động Thời gian thực (Real-time Runtime Operation)

![Luồng hoạt động thời gian thực](./diagrams/06_luong_hoat_dong_realtime.png)

## 1. Ba Luồng Vận hành Song song

1. **Luồng 1 – Định hướng Không gian (On-Demand):**
   - Kích hoạt khi người dùng ra lệnh bằng giọng nói (ví dụ: *"Tìm chìa khóa"*, *"Đường ra cửa chính"*).
   - `Whisper` chuyển giọng nói thành văn bản → `map_vision` đối chiếu bản đồ gốc với trạng thái hiện tại → nếu có vật cản hoặc đồ vật bị xê dịch, hệ thống hiệu chỉnh và phát chỉ dẫn qua `Piper TTS`.
2. **Luồng 2 – Giám sát Y tế Nền (Background Loop):**
   - Micro thu âm liên tục theo cửa sổ trượt 2 giây (không lưu ghi âm thô lên cloud để đảm bảo riêng tư).
   - `feature_librosa` + `cough_classifier` đếm số lần ho trong mỗi khoảng thời gian (ví dụ: 5 phút / 1 giờ). Nếu phát hiện chuỗi ho kéo dài bất thường, hệ thống ghi log và gửi cảnh báo cho người thân.
3. **Luồng 3 – Cảm biến Rung & An toàn (Hardware Interrupt):**
   - Cảm biến độ rung / gia tốc (IMU) liên tục đo xung lực.
   - Khi phát hiện va chạm mạnh hoặc té ngã, luồng ngắt ưu tiên cao nhất được kích hoạt: hệ thống hỏi thăm bằng giọng nói (*"Bạn có ổn không?"*) và nếu không có phản hồi xác nhận an toàn trong 10–15 giây, lập tức đẩy cảnh báo khẩn cấp về máy người thân.

## 2. Cơ chế Chống nhiễu & Tránh báo giả
- **Tiếng ho:** Chỉ ghi nhận sự kiện ho khi xác suất dự đoán `>= 0.80` và cảnh báo người thân khi tần suất vượt ngưỡng (ví dụ `>= 5 lần trong 2 phút`) thay vì gửi thông báo cho từng tiếng ho đơn lẻ.
- **Cảm biến rung:** Kết hợp ngưỡng gia tốc đỉnh + trạng thái bất động sau va chạm để phân biệt giữa việc vô tình làm rơi gậy/điện thoại và tình huống người dùng bị ngã thật sự.
