# Thiết Kế Tìm Đồ Vật Bằng Giọng Nói & Dẫn Hướng Không Gian

> **Vị trí triển khai chính:** [`code/context_brain/unified_vision_engine.py`](../../code/context_brain/unified_vision_engine.py) (`search_target_object`), [`code/api/server.py`](../../code/api/server.py), [`web_caregiver/phone_client.html`](../../web_caregiver/phone_client.html)

*(Lưu ý: Hệ thống hiện thiết kế theo mô hình trạm đơn 1 người dùng / 1 dashboard; cự ly `distance_m` được ước lượng gần đúng theo chiều cao bbox Pinhole và dùng ở mức tham khảo).*

---

## 1. Luồng xử lý chính
`Giọng nói tiếng Việt (🎤 Nói)` $\rightarrow$ `Entity Mapping (Từ khóa -> YOLO / Thuốc / Tiền)` $\rightarrow$ `Phân vùng 3 hướng + Pinhole Distance` $\rightarrow$ `Audio Earcons + TTS tiếng Việt + Rung Haptic`

- **Phân vùng hướng theo tâm ngang $x_c = \frac{x_1 + x_2}{2W}$:**
  - $x_c < 0.35$: Quay sang trái (`TURN_LEFT`).
  - $0.35 \le x_c \le 0.65$: Đi thẳng phía trước (`OBJECT_FOUND`).
  - $x_c > 0.65$: Quay sang phải (`TURN_RIGHT`).
- **Chạm đích:** Khi `distance_m <= 0.8m` $\rightarrow$ phát `CHIME_ARRIVED` + rung Haptic + thông báo *"Đã đến nơi! [Vật thể] ngay trước mặt bạn!"*.

---

## 2. Cơ chế Ghim Đối tượng (Pinning), Neo Mốc (Anchor) & Hủy Phiên (`search_id`)
1. **Object Pinning (`_pinned_box`):** Khi có nhiều vật cùng loại (ví dụ 2 laptop), hệ thống ưu tiên giữ đối tượng có IoU $\ge 0.20$ với khung đã ghim ở frame trước để tránh nhảy mục tiêu qua lại.
2. **Anchor Recovery (`_search_anchor`):** Nếu vật thể vừa trượt khỏi khung hình (trong vòng 8 giây), hệ thống dựa vào mép thoát $(x_c, y_c)$ cuối cùng để nhắc người dùng quay nhẹ trái/phải/lên/xuống thay vì báo mất dấu ngay.
3. **Đồng bộ `search_id`:** Mỗi lần bắt đầu hoặc nhấn `Hủy` (`CANCEL_SEARCH`), `search_session_id` tăng lên để loại bỏ hoàn toàn các kết quả AI cũ đang chạy dở trong background worker.
