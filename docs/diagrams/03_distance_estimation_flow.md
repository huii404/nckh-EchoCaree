# Sơ đồ 3: Luồng Ước lượng Khoảng cách (Mét) từ Camera (Mermaid)

```mermaid
flowchart TD
    A["Frame ảnh từ Camera"] --> B["MediaPipe Object Detector<br/>(Apache-2.0)"]
    A --> C["Depth-Anything-V2-Small Metric Indoor<br/>(Apache-2.0)"]

    B --> D["Lấy nhãn đồ vật (label) + khung bao (bbox)<br/>+ hướng ngang (Trái / Giữa / Phải)"]
    C --> E["Bản đồ độ sâu toàn khung hình (đơn vị: mét)"]

    D --> F["Cắt vùng lõi 30–40% ở tâm bbox<br/>(loại bỏ nhiễu tường phía sau)"]
    E --> F

    F --> G["Tính trung vị (Median) khoảng cách d (mét)"]
    G --> H{"Có vật mốc chuẩn<br/>(cửa/gạch)?"}
    H -->|"Có"| I["Hiệu chuẩn tỷ lệ bằng công thức Pinhole"]
    H -->|"Không"| J["Giữ nguyên khoảng cách Metric Depth"]

    I --> K["Làm tròn 0.5m & kiểm tra sai lệch Map gốc"]
    J --> K
    K --> HAPTIC{"Khoảng cách < 1.5m?"}
    HAPTIC -->|"Có"| VIB["Kích hoạt Cảnh báo Rung (Haptic) / Bíp nhanh dần"]
    HAPTIC -->|"Không"| L["Phát TTS: 'Phía trước 1.5 mét bên phải có ghế'"]
    VIB --> L
```
