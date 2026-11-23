# Biên bản: Lọc phạm vi demo và cập nhật sơ đồ

**Ngày:** 23/11/2026  
**Thực hiện:** Codex theo yêu cầu của nhóm

## Đối chiếu hiện trạng

Đã dùng Windows `tree /F /A` để xem cây `code/`, `web_caregiver/`, `configs/` và `docs/diagrams/`, sau đó đối chiếu với sơ đồ kiến trúc, SOS, khoảng cách, training pipeline và caregiver UI.

Các nhóm module hiện có gồm `map_vision`, `medicine_ocr`, `vnd_currency`, `voice_io`, `sos_engine`, `lifestyle_tracker`, `context_brain`, `api` và dashboard caregiver. Sự tồn tại trong cây không đồng nghĩa tất cả đã được kiểm thử end-to-end.

## Phạm vi demo đã phân loại

- **Giữ:** vật cản/khoảng cách, map nhà JSON, thuốc/OCR, tiền VNĐ, TTS/cảnh báo phía người dùng và dashboard caregiver.
- **Giữ giới hạn:** SOS xác minh/cảnh báo dùng trigger voice/nút hoặc kịch bản demo đã kiểm thử; webhook phụ thuộc endpoint.
- **Tạm hoãn khỏi demo:** theo dõi bước/km, giờ ngủ/thức, bất động, Lifestyle/PyOD và cảnh báo do bất thường lối sống. Phone sensor page không nằm trong checklist bắt buộc.
- **Không dùng làm luồng chính:** External Vision API fallback vì phụ thuộc cấu hình mạng/khóa.
- Không xóa module nguồn trong giai đoạn chốt demo; chỉ thu gọn sơ đồ, tài liệu trình bày và checklist.

## Tài liệu cập nhật

- Báo cáo đánh giá: thêm kết quả đối chiếu cây repo, ma trận tính năng, cách lọc và danh sách tài liệu cần gắn nhãn.
- Tạo `docs/diagrams/06_pham_vi_demo_30_11.md` làm sơ đồ cho demo, liên kết từ README và tài liệu ý tưởng.
- Gắn chú thích ở sơ đồ tổng thể/SOS/training để phân biệt kiến trúc toàn repo với phạm vi demo.

## Logic phụ đề xuất sau rà notifier

- `CaregiverNotifier` hiện gửi HTTP webhook cho SOS escalation; chưa thấy SMTP/email trong code hoặc `.env.example`.
- Đề xuất email chỉ cho SOS đã leo thang/cảnh báo nghiêm trọng đã xác nhận; không gửi từng frame vật cản hay từng lần OCR.
- Kèm dedupe/idempotency, retry giới hạn, chạy nền, trạng thái gửi riêng theo kênh và nhãn DEMO.
- Email tối thiểu hóa thông tin y tế; cần tài khoản/địa chỉ thử nghiệm trước khi hứa gửi thật. Nếu không có, ghi là backlog/mô phỏng.
