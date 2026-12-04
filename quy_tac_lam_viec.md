# Quy tắc làm việc – EchoCare v2

Tài liệu này quy định các nguyên tắc chung khi phát triển, chỉnh sửa mã nguồn, cập nhật tài liệu và làm việc trên dự án **EchoCare v2**.

---

## 1. Quy tắc cốt lõi

1. **Định dạng quy tắc**: Lưu và duy trì quy tắc làm việc tại file `quy_tac_lam_viec.md` (không dấu, định dạng Markdown).
2. **Đồng bộ tài liệu (`.docx`, `.md`)**: Mọi thay đổi về mã nguồn, tính năng, API, cấu hình hoặc kiến trúc **bắt buộc** phải cập nhật tương ứng vào các file tài liệu `.md` (như `README.md`, `docs/*.md`) và các file `.docx` liên quan (ví dụ hồ sơ mô tả trong `docs/noi-quy/`).
3. **Ghi nhật ký thay đổi (Changelog / README Log)**: Sau mỗi lần chỉnh sửa, phải ghi rõ **đã thay đổi phần nào, file nào, lý do và kết quả** vào mục nhật ký (`## Log` / `Changelog`) trong `README.md` (hoặc file log được chỉ định).

---

## 2. Quy trình phát triển & chỉnh sửa code

- **Đọc kỹ trước khi sửa**: Luôn kiểm tra luồng hoạt động hiện tại và các module liên quan (`app/`, `web/`, `configs/`, `tests/`) trước khi thay đổi.
- **Thử nghiệm tách biệt**: Các tính năng mới hoặc thử nghiệm (như voice, RSS, TTS, cảm biến) nên được kiểm chứng trong `tests/` trước khi tích hợp chính thức vào `app/`.
- **Kiểm thử sau khi sửa**:
  - Chạy lại các bài test liên quan trong `tests/` sau mỗi thay đổi.
  - Nếu sửa mã backend (`app/`), cần dừng tiến trình Uvicorn cũ và khởi động lại để xác minh thực tế.
  - Kiểm tra không phát sinh lỗi hồi quy trên các luồng chính (Camera AI, Voice, Care/Dashboard).
- **Giữ code gọn và nhất quán**: Không để lại code thừa, file tạm không dùng đến, hoặc logic trùng lặp. Nếu thêm biến môi trường mới, phải cập nhật vào `.env.example`.

---

## 3. Quản lý Model AI & Dữ liệu

- **Không ghi đè checkpoint gốc**: Khi huấn luyện hoặc cập nhật model YOLO mới (đồ vật, tiền, thuốc...), sử dụng `tools/promote_model.py` để tạo phiên bản mới kèm SHA-256 và manifest, tuyệt đối không ghi đè trực tiếp lên checkpoint nền.
- **Bảo vệ dữ liệu người dùng**:
  - Không commit dữ liệu thật (`data/echocare.db`, `.env`, thông tin SMTP, mật khẩu, dữ liệu nhạy cảm) lên kho mã nguồn.
  - Không lưu trữ frame camera YOLO vào nhật ký hệ thống hoặc cơ sở dữ liệu chăm sóc.
- **Trung thực về giới hạn kỹ thuật**: Trong tài liệu và báo cáo NCKH/cuộc thi, luôn nêu rõ phạm vi hoạt động và giới hạn của prototype (ví dụ: độ chính xác model, thiết bị hỗ trợ, cảnh báo cảm biến chỉ mang tính tham khảo).

---

## 4. Quy tắc trình bày & bàn giao sau mỗi phiên làm việc

Mỗi khi hoàn thành một tác vụ hoặc yêu cầu chỉnh sửa, cần tóm tắt rõ ràng:
1. **Phần đã thay đổi**: Liệt kê file/module đã sửa hoặc thêm mới.
2. **Tài liệu đã cập nhật**: Xác nhận đã cập nhật `.md` / `.docx` và ghi `README` log chưa (nếu chưa cập nhật `.docx` tự động được thì phải nhắc rõ phần cần bổ sung thủ công).
3. **Trạng thái kiểm thử**: Đã chạy lệnh test/kiểm tra nào và kết quả thực tế ra sao.
