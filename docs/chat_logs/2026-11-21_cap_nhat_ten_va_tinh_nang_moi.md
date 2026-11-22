# Biên bản Trao đổi User & AI — Ngày 2026-11-21 (Cập nhật Tên đề tài & Tính năng mới)

## Chủ đề
Đánh giá trùng lặp tên `Wayfinder`, bàn giao phần Web/Sensor sang Huyphan và bổ sung 2 tính năng mới sát thực tế người khiếm thị.

## Quyết định chính
1. **Khép lại phần Web Dashboard (`web_caregiver/`) & cảm biến điện thoại phía Đức Huy:** Bàn giao cho Huyphan tiếp tục hoàn thiện UI/QA; Đức Huy tập trung 100% vào lõi AI/ML.
2. **Ghi nhận sự trùng lặp tên cần đổi gấp:** Tên cũ `Wayfinder` trùng với chuẩn quốc tế **Wayfindr** (Anh) và chỉ phản ánh mảng tìm đường → **Đã chốt đổi tên chính thức thành `nckh-EchoCaree`** (cập nhật 2026-11-22).
3. **Bổ sung 2 tính năng mới vào tài liệu & kế hoạch:**
   - **Cảnh báo Rung (Haptic) / bíp tần số tăng dần theo khoảng cách vật cản** (`< 1.0–1.5m`) để phản xạ nhanh hơn chờ đọc câu TTS dài.
   - **Nhận diện mệnh giá Tiền Việt Nam (VNĐ)** giúp người khiếm thị tự chủ khi mua bán.
4. **Đồng bộ tài liệu:** Cập nhật `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `docs/03_du_lieu_va_nguon_train_data.md`, `plan.md`, `docs/CHANGELOG_CODE.md` và `tree.txt`.
