# Prompt 01 — Khung ứng dụng và chuyển động

Đọc Prompt 00. Rà soát `index.html`, `styles.css`, `app.js`, `phone_client.html`; làm shell responsive gồm header kết nối/tài khoản, tabs, nội dung, toast, dialog đăng nhập và banner SOS.

## Chuyển động

- Tab: opacity/translate nhẹ trong 140–220 ms; giữ state và focus.
- Card/KPI: hover/focus tinh tế, tránh phóng lớn.
- Toast/SOS: opacity/translate; cảnh báo khẩn chỉ rung nhẹ một lần, không nhấp nháy vô hạn.
- Loading: skeleton/spinner có nhãn screen reader, tránh layout shift.
- Map marker: animate vị trí đã lọc; hủy animation cũ khi có dữ liệu mới, tab ẩn hoặc đổi kích thước.
- Phone: trạng thái camera/listening/connection luôn có chữ, animation không thay văn bản.

Ưu tiên `transform`/`opacity`; bổ sung `prefers-reduced-motion: reduce`. Tránh `transition: all`, blur lớn, parallax và animation liên tục. Dùng focus-visible, `aria-selected`/`aria-controls` khi phù hợp, thao tác bàn phím và giữ focus sau đổi tab.

Không đổi API trong prompt này. Bàn giao diff nhỏ, breakpoints và tương tác đã rà soát.
