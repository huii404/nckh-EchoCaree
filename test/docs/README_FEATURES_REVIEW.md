# TÀI LIỆU REVIEW CÁC TÍNH NĂNG VÀ CẤU TRÚC PHÂN LOẠI THƯ MỤC `test/`

> Toàn bộ mã nguồn thử nghiệm, nghiên cứu tối ưu và kiểm thử được quản lý độc lập trong thư mục `test/` nhằm đảm bảo an toàn tuyệt đối cho mã nguồn chính (`code/`).

---

## I. CẤU TRÚC THƯ MỤC PHÂN THEO NHIỆM VỤ CHỨC NĂNG

```
test/
├── docs/                        # Toàn bộ tài liệu kỹ thuật, nghiên cứu và review
│   ├── README_FEATURES_REVIEW.md # Bảng tổng hợp review ngắn gọn từng tính năng
│   ├── y_tuong_tim_vat_the_bang_giong_noi.md # Thiết kế Input -> Output tìm đồ vật bằng giọng nói
│   ├── nghien_cuu_kien_truc_video_stream_va_ai_cascade.md
│   ├── nghien_cuu_model_tien_va_he_thong.md
│   └── nghien_cuu_toi_uu_core_va_camera.md
│
├── ai_models/                   # Các module kết nối và đánh giá Model AI
│   ├── test_connected_ai_models.py   # Bộ tích hợp 3 Model: Người, Tiền, Thuốc
│   ├── eval_confusion_matrix.py      # Đánh giá ma trận nhầm lẫn model Tiền VNĐ
│   ├── eval_currency_details.py      # Đánh giá chi tiết từng mệnh giá cotton/polymer
│   └── test_improved_currency.py     # Thử nghiệm ngưỡng động chống Background Bias
│
├── phone_simulator_web/         # Hệ thống Giả lập Điện thoại & Caregiver Dashboard
│   ├── phone.html                    # Web di động thu camera, cảm biến gia tốc, con quay, GPS
│   ├── dashboard_live.html           # Dashboard giám hộ nhận video, AI HUD, radar y tế 5km
│   ├── phone_server_bridge.py        # Server FastAPI trung chuyển WebSocket luồng kép
│   └── cloudflared.exe               # Đường hầm Cloudflare HTTPS cho điện thoại
│
├── geo_search/                  # Bộ máy tìm kiếm địa chỉ & cơ sở y tế bán kính 5km
│   ├── fast_geo_search.py            # Thuật toán L1 RAM Cache + L2 SQLite Spatial Index
│   └── vietnam_medical_places.sqlite # Database danh bạ 40+ bệnh viện, nhà thuốc Đà Nẵng
│
├── crawler/                     # Bộ cào dữ liệu thuốc Việt Nam
│   ├── crawler_thuoc_vietnam.py      # Crawler tự động cào ảnh thuốc chuẩn
│   └── dataset_thuoc/                # 40 ảnh mẫu (20 kem bôi + 20 vỉ thuốc to)
│
└── benchmarks/                  # Đánh giá hiệu năng và so sánh
    └── benchmark_cpp_vs_python.py    # Benchmark Python thuần vs C++ DLL
```

---

## II. BẢNG REVIEW NGẮN GỌN TỪNG TÍNH NĂNG ĐÃ PHÁT TRIỂN

### 1. Tính năng: Cảnh Báo Vật Cản Cự Ly Gần (Proximity Warning $\le 1.0\text{m}$) Kèm Âm Thanh Tút & Voice Tiếng Việt
- **Dùng cho trường hợp gì**: Khi người khiếm thị đang đi bộ, nếu phía trước có người, bàn ghế, cửa hoặc cầu thang ở khoảng cách nguy hiểm ($\le 1.0\text{m}$), hệ thống phải báo động tức thì để tránh va chạm chấn thương.
- **Cơ chế hoạt động**:
  - Model YOLOv8 Open Images v7 ước lượng khoảng cách dựa trên tỷ lệ chiều cao Bounding Box.
  - Khi khoảng cách $\le 1.0\text{m}$:
    + **Hộp BBox**: Đổi sang màu đỏ rực `#ef4444`.
    + **Âm thanh TÚT (Beep Tone)**: Dùng Web Audio API phát tần số đanh 920Hz (dứt khoát, không cần file mp3).
    + **Voice tiếng Việt**: Tự động phát âm thanh cảnh báo: *"CẢNH BÁO: [Vật cản/Người] ở rất gần, cách 0.8 mét!"*.
    + **Rung Haptic điện thoại**: Bắn xung rung `[250, 80, 250]ms` về máy người khiếm thị.
- **Vị trí code**: `test/ai_models/test_connected_ai_models.py`, `test/phone_simulator_web/dashboard_live.html`, `test/phone_simulator_web/phone.html`.
- **Cách kiểm thử**: Đưa tay hoặc đồ vật lại gần camera điện thoại dưới 1 mét, Dashboard và điện thoại sẽ phát tiếng "TÚT TÚT" và giọng nói cảnh báo.

---

### 2. Tính năng: Bộ Ba Model AI Kết Nối Tập Trung (YOLO Người + Tiền VNĐ + Thuốc Y Tế)
- **Dùng cho trường hợp gì**: Nhận diện đa mục đích trong cuộc sống của người khiếm thị: vừa dẫn đường tránh người và đồ vật, vừa phân loại tiền khi đi chợ/mua sắm, vừa kiểm tra vỉ thuốc/hộp thuốc khi uống.
- **Cơ chế hoạt động**:
  - **Người & Đồ đạc**: Nạp `models/yolov8s-oiv7.pt` (Google Open Images v7 với hơn 600 lớp vật thể, nhận diện laptop, bàn phím, chuột, cửa, người, khuôn mặt).
  - **Tiền VNĐ**: Nạp `models/vnd_currency_mobilenet.pth` phân loại mệnh giá polymer & cotton trong 11ms.
  - **Thuốc Y Tế**: Nạp `models/medicine_box_classifier.pth` kết hợp `BlisterPackDetector` quét cụm hốc viên thuốc trong 12ms.
- **Vị trí code**: `test/ai_models/test_connected_ai_models.py`.
- **Cách kiểm thử**: Chạy `python test/ai_models/test_connected_ai_models.py` hoặc chuyển mode trực tiếp trên Dashboard.

---

### 3. Tính năng: Luồng Video Kép Bất Đồng Bộ (Zero-Copy Dual-Pipe Stream)
- **Dùng cho trường hợp gì**: Truyền hình ảnh camera từ điện thoại người khiếm thị về máy tính người giám hộ để xem trực tiếp và phân tích AI mà điện thoại không bị nóng máy, không bị đơ.
- **Cơ chế hoạt động**:
  - **Pipe 1 (Video Pass-through)**: Chuyển tiếp byte nhị phân JPEG qua WebSocket trong < 5ms. Đạt tốc độ 15-20 FPS mượt mà.
  - **Pipe 2 (AI Inference Pool)**: Luồng ngầm trên PC chạy AI ở tốc độ 4-6 FPS, gửi gói tin JSON nhẹ (~200 bytes) để vẽ BBox lên Canvas trong suốt. Video không bao giờ bị khựng khi AI xử lý.
- **Vị trí code**: `test/phone_simulator_web/phone_server_bridge.py`.
- **Cách kiểm thử**: Mở song song link điện thoại và Dashboard trên laptop.

---

### 4. Tính năng: Tìm Kiếm Cơ Sở Y Tế Bán Kính 5km Siêu Tốc (< 1ms)
- **Dùng cho trường hợp gì**: Khi người khiếm thị té ngã hoặc cần cấp cứu, người giám hộ bấm nút dò trạm y tế, bệnh viện, nhà thuốc gần nhất quanh vị trí GPS thật.
- **Cơ chế hoạt động**:
  - Thay thế cách gọi OSM Overpass qua mạng nước ngoài (mất 5-9 giây) bằng cơ sở dữ liệu SQLite cục bộ `vietnam_medical_places.sqlite` + Bộ đệm L1 RAM Spatial Grid.
  - Phản hồi trong **0.6 – 1.5 mili-giây** (nhanh gấp 5.000 lần, hoạt động 100% offline).
- **Vị trí code**: `test/geo_search/fast_geo_search.py`.
- **Cách kiểm thử**: Chạy `python test/geo_search/fast_geo_search.py` hoặc bấm "Dò tức thì" trên Dashboard.

---

### 5. Tính năng: Thuật Toán Quán Tính Trọng Lực Kép (Dual Tilt Engine) Cho Cảm Biến Góc Nghiêng & GPS Đa Tầng
- **Dùng cho trường hợp gì**: Đo góc cúi người, ngửa người, nghiêng người và vị trí GPS của người khiếm thị khi di chuyển mà không bị lỗi đứng số `0°`.
- **Cơ chế hoạt động**:
  - Tính góc nghiêng trực tiếp từ vector gia tốc trọng trường $\vec{g} = (g_x, g_y, g_z)$ của cảm biến gia tốc (`devicemotion`), đảm bảo 100% điện thoại nghiêng là đổi số.
  - GPS đa tầng: Bắt nhanh vị trí Wifi/Cellular trong phòng kín (< 2s), chuyển tiếp sang GPS vệ tinh ngoài trời, tự động đồng bộ lên Dashboard.
- **Vị trí code**: `test/phone_simulator_web/phone.html`, `test/phone_simulator_web/dashboard_live.html`.
- **Cách kiểm thử**: Nghiêng hoặc lật điện thoại, mục "Tư thế / Góc nghiêng" trên Dashboard nhảy độ tức thì.

---

### 6. Tính năng: Hệ Thống Ký Hiệu Âm Thanh Đa Âm Sắc (Audio Earcons Synthesizer) & Định Hướng Tìm Đồ Vật
- **Dùng cho trường hợp gì**: Thay thế câu nói dài dòng bằng các ký hiệu âm thanh âm chuẩn (Earcons) tức thì (0ms) giúp người khiếm thị phản xạ ngay lập tức khi tìm đồ, rẽ hướng hoặc gặp nguy hiểm.
- **Cơ chế hoạt động**:
  - Tự tổng hợp sóng âm bằng Web Audio API không cần tải file mp3:
    + 🚨 **TÚT TÚT dồn dập (960Hz - 1100Hz)**: Báo động vật cản sát người ($\le 1.0\text{m}$).
    + 🔔 **TING CHIME (C6 - E6: 1046Hz - 1318Hz)**: Báo hiệu camera đã bắt trúng đồ vật cần tìm (Laptop, Bút, Thuốc).
    + 🧭 **RADAR PING (440Hz)**: Âm sonar êm dịu khi xoay camera quét phòng.
    + ↔️ **TRƯỢT TONE (500Hz - 750Hz)**: Hướng dẫn rẽ trái / rẽ phải.
    + 🎉 **CHIME 3 NỐT (C6 - E6 - G6)**: Báo hiệu đã đến đích ngay trước mặt.
- **Vị trí code & tài liệu**: `test/phone_simulator_web/phone.html`, `test/docs/y_tuong_tim_vat_the_bang_giong_noi.md`.
- **Cách kiểm thử**: Mở web điện thoại, các tín hiệu âm thanh tự động kích hoạt theo từng loại sự kiện AI.

---

### 7. Tính năng: Tìm Kiếm Đồ Vật Bằng Giọng Nói & Dẫn Hướng Không Gian (Voice Object Finder)
- **Dùng cho trường hợp gì**: Khi người khiếm thị làm rơi hoặc muốn tìm đồ vật trong phòng (Laptop, Chuột, Bàn phím, Cây bút, Vỉ thuốc, Tiền rơi trên bàn).
- **Cơ chế hoạt động**:
  - **Input giọng nói:** Bấm micro hoặc nói tiếng Việt (VD: *"Tìm laptop"*, *"Bút ở đâu"*, *"Tìm tiền"*).
  - **YOLO Spatial Scan:** Camera quét không gian và tính tâm ngang $x_c$:
    + $x_c < 35\%$: Phát âm trượt trầm $\to$ Báo *"Ở chếch bên trái"*.
    + $35\% \le x_c \le 65\%$: Phát âm Ting thanh $\to$ Báo *"Đi thẳng phía trước"*.
    + $x_c > 65\%$: Phát âm trượt cao $\to$ Báo *"Ở chếch bên phải"*.
  - **Khoảng cách & Đích đến:** Đo mét qua Pinhole. Khi $d \le 0.8\text{m}$, phát tiếng Chime 3 nốt ngân vang + Rung Haptic báo: *"Đã đến nơi, [Tên đồ vật] ngay trước mặt bạn!"*.
- **Vị trí code**: `test/ai_models/test_connected_ai_models.py`, `test/phone_simulator_web/phone.html`, `test/phone_simulator_web/dashboard_live.html`.
- **Cách kiểm thử**: Trên điện thoại hoặc Dashboard, bấm nút `🎤 Nói` hoặc chọn chip `💻 Laptop` / `🖊️ Bút` / `💵 Tiền`, sau đó lia camera qua bàn làm việc.

---

## III. CẤU HÌNH BẢO VỆ GITHUB (.gitignore)

Đã cập nhật file `.gitignore` ở gốc dự án:
- ✅ **Cho phép**: Push toàn bộ mã nguồn `test/**/*.py`, `test/**/*.html`, `test/**/*.js`, `test/**/*.md`, `test/**/*.json` để tránh mất công sức nghiên cứu.
- 🚫 **Chặn triệt để**:
  - File chạy nhị phân: `test/**/*.exe` (cloudflared.exe)
  - Cơ sở dữ liệu: `test/**/*.sqlite`, `test/**/*.db`
  - Ảnh rác/ảnh debug tạm: `test/**/debug_*.jpg`, `test/**/debug_*.png`
  - Dataset ảnh dung lượng lớn: `test/crawler/dataset_thuoc/**/*.jpg`
  - Bytecode: `test/**/__pycache__/`
  - API Keys & Secrets: `.env`, `.env.*`
