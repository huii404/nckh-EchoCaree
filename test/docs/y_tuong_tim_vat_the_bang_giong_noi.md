# THIẾT KẾ Ý TƯỞNG: TÌM ĐỒ VẬT BẰNG GIỌNG NÓI & DẪN HƯỚNG KHÔNG GIAN
## (VOICE-GUIDED SPATIAL OBJECT FINDER FOR BLIND NAVIGATION)

> **Mô hình luồng thông tin ngắn gọn (Phong cách Google Tìm Kiếm):**  
> `INPUT (Giọng nói tiếng Việt)` $\longrightarrow$ `AI PIPELINE (STT -> YOLO Spatial Tracker -> Distance)` $\longrightarrow$ `OUTPUT (Ký hiệu âm thanh Earcons + Điều hướng rẽ/thẳng + Cự ly mét)`

---

## I. ĐỐI CHIẾU VỚI TÀI LIỆU HIỆN CÓ (`docs/DANH_SACH_TINH_NANG.md`)

| Thành phần kỹ thuật | Hiện trạng trong dự án (`docs/DANH_SACH_TINH_NANG.md`) | Khoảng trống cần làm mới trong `test/` |
| :--- | :--- | :--- |
| **1. Nhận diện giọng nói (STT)** | Đã có `code/voice_io/stt_engine.py` (PhoWhisper / faster-whisper) nhưng **chỉ xử lý lệnh SOS và điều hướng chung**. | Cần module **Entity Extractor**: Trích xuất tên món đồ người dùng hỏi (VD: *"Tìm laptop"*, *"Bút ở đâu"*, *"Tìm vỉ thuốc"*). |
| **2. Nhận diện vật thể** | Đã có `models/yolov8s-oiv7.pt` (600 nhãn Open Images v7) và `models/medicine_box_classifier.pth`. | Cần **Target Filter**: Chỉ theo dõi duy nhất vật thể mục tiêu mà người dùng yêu cầu, bỏ qua các vật thể phụ để tránh nhiễu. |
| **3. Xác định hướng (Trái/Thẳng/Phải)** | Chưa có logic tính toán góc lệch tâm (Azimuth deviation) trên khung camera. | Cần thuật toán **Phân vùng 3 góc camera ($X$-axis)** kết hợp Con quay điện thoại (`Orientation Heading`). |
| **4. Khoảng cách & Ký hiệu âm thanh** | Đã có công thức Pinhole cơ bản và cảnh báo vật cản $\le 1\text{m}$. | Cần **Hệ thống Ký hiệu âm thanh đa âm sắc (Earcons)**: Âm Ping khi dò tìm, âm Ting khi phát hiện, âm Trượt khi rẽ, âm Chime khi chạm đích. |

---

## II. CHI TIẾT 3 PHẦN THI CÔNG Ý TƯỞNG

```mermaid
flowchart LR
    A["🎤 INPUT<br/>'Laptop ở đâu?'"] --> B["1. STT & Mapping<br/>'laptop' -> Class ID 338"]
    B --> C["2. YOLO Camera Scan<br/>Xoay camera xung quanh"]
    C --> D{"3. Xác Định Hướng<br/>Tọa độ x_center"}
    D -->|"Lệch trái (<35%)"| E1["Âm trượt trầm ↘️<br/>'Ở bên trái'"]
    D -->|"Chính giữa (35-65%)"| E2["Âm Ting thanh 🔔<br/>'Đi thẳng'"]
    D -->|"Lệch phải (>65%)"| E3["Âm trượt cao ↗️<br/>'Ở bên phải'"]
    E2 --> F["4. Đo khoảng cách d<br/>Pinhole Distance"]
    F -->|"d <= 0.8m"| G["🎉 Âm Chime 3 nốt<br/>'Đã tới, ngay trước mặt!'"]
```

---

### PHẦN 1: THU ÂM GIỌNG VIỆT & TRÍCH XUẤT TÊN ĐỒ VẬT (INPUT & INTENT)
- **Cơ chế thu âm:**
  - Trên điện thoại: Sử dụng **Web Speech Recognition API** (với cờ `lang: 'vi-VN'`) hoặc gửi đoạn ghi âm nhị phân ngắn qua WebSocket về backend xử lý bằng `faster-whisper-small`.
  - Chống ồn: Cắt bỏ khoảng lặng (Voice Activity Detection - VAD).
- **Bộ từ điển ánh xạ (Vietnamese Entity to YOLO Label Mapping):**
  - *"Máy tính" / "Laptop"* $\longrightarrow$ Label OpenImages: `Laptop` / `Computer monitor`
  - *"Bàn phím"* $\longrightarrow$ Label OpenImages: `Computer keyboard`
  - *"Chuột máy tính"* $\longrightarrow$ Label OpenImages: `Computer mouse`
  - *"Bút / Viết"* $\longrightarrow$ Label OpenImages: `Pen` / `Office supplies`
  - *"Tivi / Màn hình"* $\longrightarrow$ Label OpenImages: `Television`
  - *"Cốc / Ly nước"* $\longrightarrow$ Label OpenImages: `Mug` / `Coffee cup` / `Drink`
  - *"Hộp thuốc / Vỉ thuốc"* $\longrightarrow$ Label Model Thuốc: `vi_thuoc` / `hop_thuoc`
  - *"Tiền"* $\longrightarrow$ Label Model Tiền: `vnd_polymer`
- **Output của Phần 1:** Trả về mã mục tiêu: `target_object = "Laptop"`, đưa hệ thống vào trạng thái **`SEARCH_MODE`**.

---

### PHẦN 2: TÍNH NĂNG ĐỊNH HƯỚNG KHÔNG GIAN (TRÁI, THẲNG, PHẢI)
Khi người khiếm thị cầm điện thoại xoay vòng quanh phòng:
- **Tọa độ tâm ngang khung hình ($x_{\text{center}}$):**
  Giả sử khung ảnh có chiều rộng $W = 480\text{px}$, tâm vật thể có hoành độ $x_c = \frac{x_1 + x_2}{2W}$.
  - **Lệch Trái ($x_c < 0.35$):**
    - *Ký hiệu âm thanh:* Âm lướt tần số giảm dần $750\text{ Hz} \to 500\text{ Hz}$.
    - *Khẩu lệnh:* *"Quay sang trái một chút. [Tên đồ vật] ở chếch bên trái, cách khoảng X mét."*
  - **Chính Giữa ($0.35 \le x_c \le 0.65$):**
    - *Ký hiệu âm thanh:* Âm **TING** thanh thót ($1046\text{ Hz} \to 1318\text{ Hz}$).
    - *Khẩu lệnh:* *"Đi thẳng phía trước. [Tên đồ vật] ở ngay phía trước, cách khoảng X mét."*
  - **Lệch Phải ($x_c > 0.65$):**
    - *Ký hiệu âm thanh:* Âm lướt tần số tăng dần $500\text{ Hz} \to 750\text{ Hz}$.
    - *Khẩu lệnh:* *"Quay sang phải một chút. [Tên đồ vật] ở chếch bên phải, cách khoảng X mét."*
- **Kết hợp La bàn điện thoại (Compass / Gyro Heading):**
  Nếu vật thể chưa lọt vào khung hình, hệ thống hướng dẫn xoay người theo góc la bàn: *"Tiếp tục xoay phải để tìm..."*.

---

### PHẦN 3: ĐO KHOẢNG CÁCH & ÂM THANH BÁO ĐÍCH ĐẾN
- **Tính khoảng cách theo công thức Pinhole:**
  $$d = \frac{f \times H_{\text{thực}}}{h_{\text{bbox}}}$$
- **Hệ thống cấp độ cảnh báo theo cự ly:**
  1. **Xa ($d > 2.0\text{m}$):**
     - Âm Radar Ping nhịp thưa ($1.2\text{s}$/lần).
     - Khẩu lệnh: *"Laptop ở hướng thẳng, cách khoảng 2.5 mét"*.
  2. **Tiến gần ($0.8\text{m} < d \le 2.0\text{m}$):**
     - Âm Radar Ping tăng nhịp ($0.5\text{s}$/lần) báo hiệu đang đi đúng hướng tiếp cận.
     - Khẩu lệnh: *"Cách 1.2 mét, chuẩn bị với tay"*.
  3. **Chạm đích ($d \le 0.8\text{m}$):**
     - Âm **CHIME 3 nốt thành công** (Do - Mi - Sol: $1046\text{ Hz} - 1318\text{ Hz} - 1568\text{ Hz}$).
     - Rung Haptic nhịp nhẹ êm `[100, 50, 200]ms`.
     - Khẩu lệnh dứt khoát: *"Đã đến nơi! Laptop ngay trước mặt bạn"*.

---

## III. BẢNG TỔNG HỢP KÝ HIỆU ÂM THANH (AUDIO EARCONS SYNTHESIZER)

| Ký hiệu âm thanh | Tần số / Dạng sóng | Ý nghĩa cho người khiếm thị | Thay thế cho câu thoại dài |
| :--- | :--- | :--- | :--- |
| 🚨 **TÚT TÚT dồn dập** | $960\text{ Hz} \to 1100\text{ Hz}$ (Sine) | Cảnh báo nguy hiểm / Vật cản sát người ($\le 1.0\text{m}$) | *"Nguy hiểm, dừng lại ngay!"* |
| 🔔 **TING CHIME (2 nốt)** | $1046.5\text{ Hz} \to 1318.5\text{ Hz}$ (Triangle) | Bắt trúng vật phẩm đang tìm kiếm | *"Đã thấy món đồ!"* |
| 🧭 **RADAR PING (Sonár)** | $440\text{ Hz}$ xung mềm (Sine) | Đang quét không gian / Đi đúng tim đường | *"Hệ thống đang dò tìm..."* |
| ↔️ **TRƯỢT TONE** | $500 \leftrightarrow 750\text{ Hz}$ (Sawtooth) | Cần rẽ trái / rẽ phải | *"Lệch hướng, hãy quay lại"* |
| 🎉 **CHIME ĐÍCH (3 nốt)** | C6 - E6 - G6 ngân vang | Đã tiếp cận thành công ($\le 0.8\text{m}$) | *"Đã đến trước mặt"* |

---

## IV. TRẠNG THÁI TRIỂN KHAI VÀ HƯỚNG DẪN KIỂM THỬ (ĐÃ HOÀN TẤT)

Tính năng đã được lập trình hoàn thiện và tích hợp vào hệ thống:
1. **Module AI Cốt Lõi (`test/ai_models/test_connected_ai_models.py`):**
   - Đã tích hợp hàm `search_target_object(frame_bgr, target_query)` với từ điển nhãn phong phú (Laptop, Bàn phím, Chuột, Bút, Cốc, Chai nước, Ghế, Bàn, Cửa, Thuốc, Tiền VNĐ).
   - Tự động chia 3 vùng không gian: Trái ($< 35\%$), Thẳng ($35\% - 65\%$), Phải ($> 65\%$).
   - Nhận diện trạng thái chạm đích ($d \le 0.8\text{m}$).
2. **WebSocket Bridge Luồng Kép (`test/phone_simulator_web/phone_server_bridge.py`):**
   - Tiếp nhận lệnh `VOICE_SEARCH_OBJECT` và `CANCEL_SEARCH`, đồng bộ 2 chiều qua `SEARCH_STARTED` / `SEARCH_CANCELLED` kèm `search_id` chống frame cũ ghi đè sau khi hủy.
   - Chạy AI ở worker nền (`_ai_worker_loop`) để không chặn vòng lặp nhận WebSocket; cung cấp endpoint `/api/v1/tts` (`edge-tts` `vi-VN-HoaiMyNeural`) phát giọng nói tiếng Việt ổn định trên điện thoại.
3. **Giao Diện Điện Thoại & Dashboard (`phone.html` & `dashboard_live.html`):**
   - Tích hợp nút micro `🎤 Nói: "Tìm laptop / thuốc / tiền..."` (Web Speech API tiếng Việt) trên điện thoại và ô tìm kiếm + micro trên Dashboard PC (không dùng nút chọn nhanh).
   - Khung chỉ dẫn điều hướng mũi tên lớn (`⬆️ ĐI THẲNG PHÍA TRƯỚC`, `⬅️ QUAY SANG TRÁI`, `➡️ QUAY SANG PHẢI`, `🎯 ĐÃ ĐẾN NƠI`) hiển thị đồng bộ trên cả điện thoại và Dashboard PC (chỉ hiện khi đang tìm kiếm), kèm nút `Hủy` dừng ngay phiên tìm kiếm.
   - Kết hợp bộ phát ký hiệu âm thanh Earcon Web Audio API (có cooldown chống spam tiếng tút) + Giọng nói tiếng Việt qua `/api/v1/tts` (fallback Web Speech API).
