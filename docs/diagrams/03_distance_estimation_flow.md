# Sơ đồ 3: Luồng Ước lượng Khoảng cách (Mét) kết hợp Bản đồ Nhà & Bộ não Ngữ cảnh

```mermaid
flowchart TD
    A["Frame ảnh từ Camera"] --> B["MediaPipe Object Detector<br/>(Apache-2.0)"]
    A --> C["Depth-Anything-V2-Small Metric Indoor<br/>(Apache-2.0)"]

    B --> D["Lấy nhãn đồ vật (label) + khung bao (bbox)<br/>+ hướng ngang (Trái / Giữa / Phải)"]
    C --> E["Bản đồ độ sâu toàn khung hình (đơn vị: mét)"]

    D --> F["Cắt vùng lõi 30–40% ở tâm bbox<br/>(loại bỏ nhiễu tường phía sau)"]
    E --> F

    F --> G["Tính trung vị (Median) khoảng cách d (mét)"]
    
    MAP["Bản đồ đo thực qua ECHOCARE_INDOOR_MAP<br/>(không dùng dữ liệu mẫu trong luồng live)"] --> LOC["IndoorLandmarkLocalizer<br/>(Ước lượng tọa độ & đối chiếu mốc)"]
    D --> LOC
    G --> LOC

    G --> H{"Có vật mốc chuẩn<br/>(cửa / gạch nền)?"}
    H -->|"Có"| I["Hiệu chuẩn tỷ lệ bằng công thức Pinhole"]
    H -->|"Không"| J["Giữ nguyên khoảng cách Metric Depth"]

    I --> K["Làm tròn 0.5m & xuất thông số vật cản"]
    J --> K

    K --> BRAIN{"Bộ não Ngữ cảnh:<br/>Khoảng cách d < 1.0m?"}
    
    BRAIN -->|"d < 1.0m (Nguy hiểm)"| DANGER_STATE["Chuyển trạng thái sang DANGER<br/>Audio Priority: OBSTACLE (Ngắt lời câu thường)"]
    DANGER_STATE --> VIB["Kích hoạt Cảnh báo Rung (Haptic) / Tiếng bíp dồn dập"]
    VIB --> TTS_WARN["TTS ngắn: 'Dừng lại, vật cản 0.5m phía trước'"]

    BRAIN -->|"d >= 1.0m (An toàn)"| GUIDE_STATE["Giữ trạng thái GUIDANCE<br/>Audio Priority: INFO (Cooldown 3s)"]
    GUIDE_STATE --> TTS_INFO["TTS định hướng: 'Phía trước 2 mét bên phải có bàn'"]

    LOC --> TELEMETRY["Đẩy vị trí mốc lên Telemetry HUD Dashboard"]
    K --> TELEMETRY
```

## Ghi chú Luồng
- **Đối chiếu bản đồ nhà:** `IndoorLandmarkLocalizer` kết hợp nhãn nhận diện với file JSON mốc phòng để định vị tương đối mà không cần phần cứng LiDAR đắt tiền.
- **Phân tầng ưu tiên cảnh báo:** Khoảng cách `< 1.0m` ngay lập tức kích hoạt trạng thái `DANGER` với mức ưu tiên `OBSTACLE` để ngắt các câu đọc dài không cần thiết, đảm bảo an toàn tuyệt đối khi người dùng di chuyển.
