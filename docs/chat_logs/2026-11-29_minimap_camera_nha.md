# Khôi phục minimap trong nhà trên camera

- **Ngày:** 2026-11-29
- **Đã sửa:** Giữ minimap tròn mờ chỉ trên preview dashboard, gỡ khỏi phone; lọc đủ 3 mốc trước depth inference và giới hạn lượt định vị 1,5 giây; tránh resize lại HUD canvas mỗi frame, bỏ blur trên ảnh live. Đồng bộ README, feature list, backlog, giao thức và sơ đồ 05.
- **Giới hạn hiện tại:** `configs/indoor_map.json` chưa có; cần map khảo sát thật qua `ECHOCARE_INDOOR_MAP`, ít nhất 3 mốc tĩnh nhận diện được và depth model metric. Chưa chạy test hoặc đo trên thiết bị.
