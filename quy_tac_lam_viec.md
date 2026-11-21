# QUY TẮC LÀM VIỆC DỰ ÁN (TEAM & AI WORKFLOW RULES)

Tài liệu này quy định các nguyên tắc bắt buộc khi phát triển dự án (bao gồm cả quá trình phối hợp giữa thành viên nhóm và AI).

## 1. Minh chứng Trao đổi User & AI

- Mọi phiên làm việc quan trọng (quyết định kiến trúc, thay đổi tính năng, sửa lỗi lớn) giữa người dùng và AI phải được lưu tóm tắt/biên bản tại thư mục `docs/chat_logs/` (đặt tên theo định dạng `YYYY-MM-DD_chu_de.md`) để làm minh chứng gửi tổ chức quản lý dự án.

## 2. Quản lý Nhánh Git (Branching)

- **Không push trực tiếp lên nhánh `main`.**
- Luôn tạo và push code lên nhánh phụ theo quy ước:
  - Tính năng mới: `feature/<ten-tinh-nang>` (ví dụ: `feature/lifestyle-tracker`)
  - Sửa lỗi: `fix/<ten-loi>`
  - Tài liệu: `docs/<ten-tai-lieu>`
- Chỉ merge vào `main` sau khi đã tự rà soát và kiểm tra không làm hỏng chức năng khác.

## 3. Vibe Code có Kiểm soát (Controlled Changelog)

- Mọi thay đổi về đoạn code, tài liệu hoặc thêm/xóa thư mục phải được ghi lại rõ ràng trong [docs/CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md) theo đúng định dạng chuẩn để dễ kiểm soát:
  ```markdown
  - **[Tên người làm] | YYYY-MM-DD HH:MM:** Nội dung thay đổi (File / thư mục bị tác động, khoảng dòng `L12–L45` và lý do thay đổi).
  ```
- Ví dụ:
  - `**[Đức Huy] | 2026-11-21 04:30:** Cập nhật lọc nhiễu EMA trong code/lifestyle_tracker/step_counter.py (L90–L145) để giảm đếm bước giả.`

## 4. Tự động Cập nhật Sơ đồ Thư mục (`tree.txt`)

- Mỗi khi có thao tác **thêm, xóa, đổi tên file hoặc thư mục**, bắt buộc chạy lại lệnh:
  ```cmd
  tree /F /A > tree.txt
  ```
- Mục đích giúp AI và thành viên mới đọc nhanh cấu trúc toàn dự án mà không cần quét thủ công.

## 5. Bảo mật API, Tài liệu & Dữ liệu Cá nhân (`.gitignore`)

- **Tuyệt đối không commit** API key, file `.env`, thông tin cá nhân thật của người dùng, hồ sơ y tế thật, hoặc dữ liệu ảnh/GPS thật lên GitHub.
- Mọi file nhạy cảm phải được khai báo trong `.gitignore`. Chỉ commit file cấu hình mẫu dạng `*_sample.json` hoặc `.env.example`.

## 6. Đồng bộ Tài liệu khi Thay đổi Tính năng

- Bất kỳ khi nào **thêm, bớt hoặc chỉnh sửa** 1 tính năng, bắt buộc cập nhật đồng bộ:
  1. [README.md](./README.md) ở thư mục gốc.
  2. File tổng hợp kỹ thuật [y_tuong_vide_coding_chi_tiet.md](./y_tuong_vide_coding_chi_tiet.md).
  3. Các sơ đồ liên quan trong `docs/diagrams/`.

## 7. Chống Làm việc Hời hợt (Self-Review & Phản biện ngầm)

- Trước khi chốt bất kỳ file tài liệu hoặc đoạn code nào:
  1. Tự đặt câu hỏi phản biện: *Có khả thi với nguồn lực/vật liệu hiện tại không? Có mâu thuẫn với định hướng Web–App–Lifestyle không? Có để sót nội dung cũ lỗi thời không?*
  2. Nếu thấy cấn hoặc bất ổn, sửa triệt để ngay trước khi hoàn tất.

## 8. Quy tắc Bổ sung (Chuẩn kỹ thuật & Pháp lý)

- **Đặt tên file/thư mục:** Dùng tiếng Anh hoặc tiếng Việt **không dấu**, viết thường dạng `snake_case` (tránh dấu cách và ký tự đặc biệt để không lỗi đường dẫn trên Windows/Linux/Git).
- **Giấy phép Mã nguồn mở (Open-Source License):** Trước khi đưa repo GitHub nào làm core, bắt buộc kiểm tra `LICENSE` và tải `README.md` về `docs/repo_reviews/` để đánh giá. Chỉ ưu tiên **MIT, Apache-2.0, BSD, ISC**; tránh các thư viện **AGPL-3.0 / GPL-3.0** nếu dự án có hướng đóng gói thương mại.
- **Kiểm tra trước khi commit:** Không commit file rác (`__pycache__/`, `.pyc`, file tạm Word `~$*.docx`, ảnh nháp).
