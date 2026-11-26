# BÁO CÁO NGHIÊN CỨU MÃ NGUỒN, ĐÁNH GIÁ DATASET & ĐỀ XUẤT NÂNG CẤP HỆ THỐNG (`test/`)

> **Phạm vi:** Nghiên cứu mã nguồn trong `test/` (và các module được import từ `code/`), **chưa chỉnh sửa code**.  
> **Nguyên tắc ghi nhận:** Tài liệu phân biệt rõ giữa **(A) Hành vi xác nhận trực tiếp từ mã nguồn/dữ liệu**, **(B) Hiện tượng thực tế do người dùng báo cáo / Giả thuyết kỹ thuật cần kiểm thử**, và **(C) Mục tiêu hiệu năng giả định cần đo đạc**.  
> **Ngày cập nhật:** 26/11/2026

---

## MỤC LỤC
1. [Phân tích nguyên nhân tiềm ẩn theo mã nguồn & Đánh giá Dataset](#1-phân-tích-nguyên-nhân-tiềm-ẩn-theo-mã-nguồn--đánh-giá-dataset)
2. [Bảng đối chiếu mã nguồn hiện tại $\rightarrow$ Hướng khắc phục dự kiến](#2-bảng-đối-chiếu-mã-nguồn-hiện-tại--hướng-khắc-phục-dự-kiến)
3. [Nghiên cứu nâng cấp Tìm kiếm Giọng nói: Neo mốc (Anchor) & Dự đoán hướng](#3-nghiên-cứu-nâng-cấp-tìm-kiếm-giọng-nói-neo-mốc--dự-đoán-hướng)
4. [Nghiên cứu Ghim đối tượng (Object Pinning) khi có nhiều vật thể giống nhau](#4-nghiên-cứu-ghim-đối-tượng-object-pinning-khi-có-nhiều-vật-thể-giống-nhau)
5. [Đề xuất bổ sung Core Python / C++ tối ưu phần cứng & Render nhanh](#5-đề-xuất-bổ-sung-core-python--c-tối-ưu-phần-cứng--render-nhanh)
6. [Lộ trình ưu tiên nâng cấp (Backlog nghiên cứu)](#6-lộ-trình-ưu-tiên-nâng-cấp-backlog-nghiên-cứu)

---

## 1. PHÂN TÍCH NGUYÊN NHÂN TIỀM ẨN THEO MÃ NGUỒN & ĐÁNH GIÁ DATASET

### 1.1. Cơ chế gây rủi ro "Nhảy model" / Ghi đè thông báo (`process_frame_auto`)
- **Xác nhận từ code ([`test_connected_ai_models.py#L432-L479`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L432-L479)):**
  - Hàm `process_frame_auto()` chạy tuần tự trên từng frame: `detect_person_and_obstacles()` $\rightarrow$ `detect_medicine()` $\rightarrow$ `detect_currency()`.
  - Các nhánh lần lượt ghi đè biến `primary_announcement` (nhánh thuốc ghi ở dòng 445, nhánh tiền ghi đè ở dòng 451, và nhánh cảnh báo nguy hiểm `danger_obstacles` ghi đè cuối cùng ở dòng 462).
  - Hệ thống không lưu trạng thái xác nhận qua nhiều frame (Temporal Hysteresis / State Lock) giữa các lần gọi từ `_ai_worker_loop` ([`phone_server_bridge.py#L69-L100`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py#L69-L100)).
- **Giả thuyết cần kiểm chứng:** Việc thiếu lọc theo thời gian cộng với cơ chế ghi đè trong từng frame là nguyên nhân hợp lý dẫn đến hiện tượng người dùng thấy thông báo bị "nhảy" giữa các model khi camera rung nhẹ hoặc độ tin cậy dao động quanh ngưỡng. Tuy nhiên, cần phân biệt rõ *ưu tiên ghi đè trong cùng một frame* với *dao động qua nhiều frame* bằng log thực nghiệm trên video.

### 1.2. Cơ chế làm tăng rủi ro "Ảo giác đối tượng" (False Positive)
*(Lưu ý: Các điểm dưới đây được xác nhận từ cấu trúc code là yếu tố làm **tăng rủi ro** phân loại nhầm; bản thân code không tự chứng minh tỷ lệ false positive cụ thể nếu chưa đo trên tập video thực tế).*

1. **Đường suy luận Tiền VNĐ (`detect_currency` & `VNDCurrencyRecognizer`):**
   - **Xác nhận từ code:** `predict_fast_visual()` ([`code/vnd_currency/currency_recognizer.py#L187-L202`](file:///g:/Code/nckh-EchoCaree/code/vnd_currency/currency_recognizer.py#L187-L202)) dùng `softmax` trên đúng 9 lớp mệnh giá (`1000..500000`), không có lớp nền (`Background / Non-Currency`). Trong `test_connected_ai_models.py`, `enable_ocr=False` (dòng 133) tắt kiểm chứng OCR; `detect_currency()` (dòng 238–301) cắt 5 ROI (`center` + 4 góc phần tư), chỉ lọc nền bằng `np.std(crop) < 20.0` (dòng 262), nhận kết quả khi `conf >= 0.65, margin >= 0.35` (`0.55 / 0.25` nếu `is_forced=True`), và tìm contour có diện tích `4%–88%` ROI mà không kiểm tra tỷ lệ khung hình chữ nhật của tờ tiền.
   - **Rủi ro:** Các bề mặt có vân (`std >= 20.0`) như bàn gỗ, quần áo, sách vở có thể bị softmax ép xác suất vào một trong 9 mệnh giá nếu vượt ngưỡng `conf/margin`.

2. **Đường suy luận Hộp thuốc (`detect_medicine`):**
   - **Xác nhận từ code ([`test_connected_ai_models.py#L379-L392`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L379-L392)):** Khi không bị `has_screen_obstacle` chặn, `detect_medicine()` đưa **toàn bộ khung hình `frame_bgr`** vào `predict_box_visual_ml()` ([`code/medicine_ocr/medicine_checker.py#L203-L235`](file:///g:/Code/nckh-EchoCaree/code/medicine_ocr/medicine_checker.py#L203-L235) — dùng softmax trên 6 lớp thuốc, không có lớp nền). Nếu vượt ngưỡng (`0.58` khi `is_forced`, `0.72` ở auto), hàm trả về một bbox cố định `[0.15w, 0.15h, 0.85w, 0.85h]`.
   - **Rủi ro:** Việc phân loại toàn khung hình trên mô hình đóng 6 lớp làm tăng nguy cơ nhận nhầm cảnh phòng bình thường thành hộp thuốc.

3. **Đường suy luận Vỉ thuốc (`BlisterPackDetector` + `detect_medicine`):**
   - **Xác nhận từ code:** `BlisterPackDetector._find_pill_clusters()` ([`code/medicine_ocr/blister_detector.py#L37-L100`](file:///g:/Code/nckh-EchoCaree/code/medicine_ocr/blister_detector.py#L37-L100)) lọc các blob theo diện tích (`0.0012–0.05` tổng diện tích), kích thước (`bw >= 8, bh >= 6`), tỷ lệ cạnh (`aspect <= 3.2`) và độ đặc (`extent >= 0.52`), rồi gom cụm $\ge 4$ blob kích thước tương đồng nằm gần nhau. Bản thân `BlisterPackDetector` **không gán confidence**; giá trị `confidence: 0.92` được gán cứng ở [`test_connected_ai_models.py#L340`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L340) khi nhận candidate đầu tiên (chỉ loại trừ nếu overlap > 25% với `avoid_bboxes` gồm `keyboard/laptop/monitor/mouse`).
   - **Giả thuyết cần kiểm thử:** Nếu YOLO bỏ sót `keyboard` hoặc gặp vật có cấu trúc lưới tương tự (nút áo, ô gạch, lỗ thông gió), `BlisterPackDetector` có nguy cơ tạo false positive với độ tin cậy hiển thị cứng `0.92`.

4. **Ngưỡng YOLO ở chế độ Tìm kiếm giọng nói:**
   - **Xác nhận từ code ([`test_connected_ai_models.py#L528`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L528)):** `search_target_object()` gọi `detect_person_and_obstacles(frame_bgr, conf_threshold=0.18)`. Ngưỡng `0.18` trên 600 lớp Open Images v7 làm tăng đáng kể khả năng xuất hiện false positive so với ngưỡng mặc định `0.35`.

### 1.3. Giải thích giả thuyết về tỉ lệ nhận diện dao động (người dùng ghi nhận ~60–90%)
*(Lưu ý: Mức 60–90% là hiện tượng người dùng quan sát khi chạy thử, chưa được đo lại bằng benchmark video trong phiên này).*
- **Các yếu tố trong code có thể gây mất ổn định:**
  1. Model tiền train trên ảnh crop chuẩn nhưng suy luận cắt 5 ROI cố định nên dễ bị lệch vật thể hoặc lẫn nền phòng.
  2. Không có cơ chế tổng hợp/làm mượt qua nhiều khung hình liên tiếp.
  3. Công thức ước lượng khoảng cách Pinhole ở [`test_connected_ai_models.py#L201`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L201) dùng hằng số chiều cao `1.8` (`1.8 / max(0.1, rel_h)`) cho mọi vật thể, khiến khoảng cách các vật nhỏ (cốc, bút, chuột, laptop) bị sai lệch; riêng tiền và thuốc trong `search_target_object()` được gán hằng số cứng `0.6m` và `0.5m` (dòng 510, 522).

### 1.4. Kiểm tra & Đánh giá Dataset hiện có

Thống kê từ cây thư mục và file `splits.csv` hiện có trong workspace (chưa chạy kiểm tra lỗi ảnh hỏng hoặc phân tích kích thước từng ảnh):

| Bộ dữ liệu | Số liệu kiểm tra được trên đĩa / manifest | Chi tiết phân bố | Nhận định & Khoảng trống |
| :--- | :--- | :--- | :--- |
| **Tiền VNĐ**<br>(`train_data/raw/vnd_currency/`) | Tổng **3.733 files** (gồm `splits.csv` + 3.732 dòng trong `splits.csv`: `train=2614`, `val=559`, `test=559`) | Theo `splits.csv`:<br>• `1000`: 601, `2000`: 607, `5000`: 602<br>• `10000`: 321, `20000`: 310, `50000`: 323, `100000`: 311, `200000`: 331, `500000`: 326 | • Nhóm cotton nhiều gần gấp đôi nhóm polymer.<br>• Không có lớp `Background / Non-Currency` trong `splits.csv`.<br>• **Cần kiểm chứng thêm:** Kiểm tra tính toàn vẹn ảnh và tỷ lệ ảnh crop vs ảnh toàn cảnh thực tế trước khi bổ sung dữ liệu. |
| **Hộp thuốc**<br>(`train_data/raw/medicine_boxes/`) | Tổng **421 files** (6 thư mục lớp thuốc) | Mỗi lớp `amlodipine_5mg`, `amoxicillin_500mg`, `metformin_500mg`, `paracetamol_500mg`, `penicillin_v`, `vitamin_c_500mg` có **70 files** (+ 1 file ở cấp thư mục). | Số lượng 70 mẫu/lớp là rất nhỏ cho bài toán phân loại thị giác đa góc nhìn/ánh sáng và thiếu lớp `non_medicine`; dễ dẫn đến overfit nếu không bổ sung dữ liệu hoặc đổi kiến trúc. |
| **Viên thuốc VAIPE**<br>(`train_data/raw/vaipe/`) | **300 files** | Dữ liệu viên thuốc | Cần đối chiếu thêm manifest và bài toán sử dụng thực tế (viên rời vs vỉ thuốc). |
| **Dataset thuốc crawl**<br>(`test/crawler/dataset_thuoc/`) | Có `metadata.json` ở cấp gốc và **40 file `.jpg`** nằm trong 2 thư mục con: `kem_boi/` (20 ảnh) và `vi_thuoc_to/` (20 ảnh). | • `kem_boi/kem_boi_000..019.jpg`<br>• `vi_thuoc_to/vi_to_000..019.jpg` | Mới ở mức tập mẫu nhỏ thử nghiệm (20 ảnh/lớp), chưa đủ để huấn luyện mô hình phân loại/nhận diện ổn định. |

---

## 2. BẢNG ĐỐI CHIẾU MÃ NGUỒN HIỆN TẠI $\rightarrow$ HƯỚNG KHẮC PHỤC DỰ KIẾN

*(Các đoạn code đề xuất dưới đây là thiết kế hướng nghiên cứu; các ngưỡng số cụ thể cần được hiệu chỉnh qua kiểm thử thực nghiệm).*

### 2.1. Tách lớp phát hiện (Detection) khỏi lớp điều phối thông báo (`process_frame_auto`)
- **Vị trí hiện tại:** [`test/ai_models/test_connected_ai_models.py#L432-L479`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L432-L479)
- **Code hiện tại:**
```python
obstacles = self.detect_person_and_obstacles(frame_bgr)
...
med = self.detect_medicine(frame_bgr, is_forced=False, has_screen_obstacle=has_screen, avoid_bboxes=avoid_boxes)
if med:
    result["boxes"].append(med)
    result["primary_announcement"] = f"Phát hiện {med['label_vi']} phía trước"

curr = self.detect_currency(frame_bgr, is_forced=False)
if curr:
    result["boxes"].append(curr)
    result["primary_announcement"] = f"Phát hiện {curr['text_vi']}"
```
- **Hướng khắc phục dự kiến:** Tách riêng phần thu thập `detections` và một bộ điều phối quyết định (`Decision / Temporal Arbiter`) xử lý ưu tiên an toàn, chống lặp và xác nhận qua nhiều frame (số frame N/M và thời gian giữ trạng thái sẽ tinh chỉnh theo FPS thực tế):
```python
# Thiết kế khái niệm:
# 1. Mỗi nhánh chỉ trả về candidate detection (class, bbox, confidence, source).
# 2. Bộ điều phối lọc nhiễu theo cửa sổ trượt N/M frame và chọn thông báo theo mức độ ưu tiên:
#    Danger Obstacle -> Medicine/Currency (đã xác nhận ổn định) -> General Obstacle.
```

### 2.2. Giảm rủi ro False Positive ở Tiền VNĐ (`detect_currency`)
- **Vị trí hiện tại:** [`test/ai_models/test_connected_ai_models.py#L258-L297`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L258-L297)
- **Code hiện tại:**
```python
if float(np.std(crop)) < 20.0:
    continue
denom, conf, margin = self.currency_recognizer.predict_fast_visual(crop)
if denom is not None and conf >= min_conf and margin >= min_margin:
    ...
```
- **Hướng khắc phục dự kiến:**
  1. Thu thập tập mẫu âm (`negative/background`) và đánh giá Precision/Recall + False Positive Rate trên video thực tế trước khi chốt ngưỡng hoặc bổ sung lớp `Background` cho model.
  2. Bổ sung **Proposal-first ROI** (hoặc kiểm tra hình học chữ nhật/tỷ lệ cạnh của contour) thay vì quét mù 5 ROI cố định.
  3. Kích hoạt OCR bất đồng bộ khi độ tin cậy nằm ở vùng phân vân để kiểm chứng chéo mà không làm nghẽn luồng video.

### 2.3. Tránh đưa toàn khung hình vào CNN phân loại hộp thuốc (`detect_medicine`)
- **Vị trí hiện tại:** [`test/ai_models/test_connected_ai_models.py#L379-L392`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L379-L392)
- **Code hiện tại:**
```python
if self.medicine_checker and hasattr(self.medicine_checker, "predict_box_visual_ml"):
    res = self.medicine_checker.predict_box_visual_ml(frame_bgr)
    min_conf = 0.58 if is_forced else 0.72
    if res and res.get("predicted_name") and res.get("confidence", 0.0) >= min_conf:
        return {..., "bbox": [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]}
```
- **Hướng khắc phục dự kiến:**
  - Chỉ chạy bộ phân loại trên **ROI ứng viên** (từ detector hộp thuốc hoặc contour vùng vật thể rõ nét ở trung tâm), không đưa cả `frame_bgr` vào CNN 6 lớp.
  - *Lưu ý quan trọng:* Nếu dự định lọc ROI theo nhãn YOLO (`box`, `package`, `bottle`), cần **kiểm thử xác minh trước** xem `yolov8s-oiv7.pt` có bắt được hộp thuốc thực tế hay không và **luôn có nhánh fallback** (ví dụ vùng trung tâm khi ở chế độ `is_forced=True`) để tránh bỏ sót hoàn toàn.

### 2.4. Cải thiện ước lượng khoảng cách & ngưỡng tìm kiếm (`detect_person_and_obstacles`, `search_target_object`)
- **Vị trí hiện tại:** [`test/ai_models/test_connected_ai_models.py#L199-L201`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L199-L201) và [`#L528`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L528)
- **Code hiện tại:**
```python
est_distance_m = round(max(0.4, min(6.0, 1.8 / max(0.1, rel_h))), 1)
...
obstacles = self.detect_person_and_obstacles(frame_bgr, conf_threshold=0.18)
```
- **Hướng khắc phục dự kiến:**
  - Phân tách chiều cao tham chiếu theo từng nhóm vật thể (người, bàn/ghế, đồ vật nhỏ trên bàn) và **hiệu chuẩn (calibrate)** hệ số tiêu cự theo camera thực tế, góc nhìn và tư thế đặt vật trước khi chốt công thức mới.
  - Tăng ngưỡng YOLO hoặc yêu cầu xác nhận liên tiếp nhiều frame thay vì chấp nhận ngay 1 detection đơn lẻ ở `conf=0.18`.

---

## 3. NGHIÊN CỨU NÂNG CẤP TÌM KIẾM GIỌNG NÓI: NEO MỐC & DỰ ĐOÁN HƯỚNG

### 3.1. Hiện trạng
- `search_target_object()` ([`test_connected_ai_models.py#L486-L623`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L486-L623)) chưa lưu trạng thái giữa các frame. Khi vật thể vừa trượt khỏi khung hình, hệ thống trả về `NOT_FOUND`.
- [`phone.html#L825-L837`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html#L825-L837) đã gửi telemetry (`heading`, `pitch`, `roll`, `steps`), nhưng [`phone_server_bridge.py`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py) hiện chỉ chuyển tiếp sang Dashboard mà **chưa truyền vào AI worker / `search_target_object()`**. Vì vậy toàn bộ logic dùng cảm biến dưới đây là **thiết kế tương lai**.

### 3.2. Đánh giá ý tưởng & Các điểm cần bổ sung
Ý tưởng **đặt mốc (Anchor) tại thời điểm thấy vật thể và hướng dẫn quay ngược/lùi lại khi camera lệch hướng** là hướng đi phù hợp. Để triển khai đáng tin cậy, cần giải quyết thêm:

1. **Truyền và kiểm định chất lượng Telemetry theo phiên (`search_id`):**
   - Bridge cần lưu `latest_telemetry` gắn timestamp và truyền cùng frame vào AI worker; quản lý state theo `search_id`.
   - Cần kiểm tra độ ổn định của la bàn (`alpha/webkitCompassHeading`) trong môi trường trong nhà (dễ nhiễu từ trường), xử lý trường hợp thiết bị không cấp quyền cảm biến hoặc bị reset/mất kết nối.
2. **Kết hợp cảm biến bước chân (`steps`) với hướng trôi khung hình (Exit Edge Vector):**
   - Nếu `steps` tăng sau khi thấy mốc ở cự ly gần $\rightarrow$ có thể người dùng đã đi lố qua vật thể (gợi ý lùi lại).
   - Lưu vị trí tâm `(xc, yc)` ở các frame cuối trước khi mất dấu: nếu vật thể trượt ra mép trái/phải/trên/dưới của khung hình, ta có tín hiệu bổ trợ ngay cả khi la bàn bị trôi.
3. **Vùng trễ, chống xoay quá đà & hết hạn mốc (TTL):**
   - Dùng trạng thái đệm `COASTING` vài frame trước khi kết luận mất dấu (tránh giật cục do motion blur).
   - Các tham số như độ rộng vùng chết (`dead-zone`), thời gian hết hạn mốc (`TTL`) và chu kỳ phát âm thanh cần được **đo và tinh chỉnh thực tế** theo độ trễ của TTS và tốc độ xoay tay người dùng, không nên cố định cứng từ đầu.

```mermaid
stateDiagram-v2
    [*] --> SCANNING: Bắt đầu phiên search_id
    SCANNING --> LOCKED: Thấy vật ổn định (Lưu Anchor + Telemetry nếu có)
    LOCKED --> COASTING: Mất dấu tạm thời (vài frame)
    COASTING --> LOCKED: Thấy lại vật
    COASTING --> RECOVER_GUIDE: Mất dấu kéo dài (Dùng Exit Vector / Δheading / Δsteps)
    RECOVER_GUIDE --> LOCKED: Đưa vật trở lại FOV
    RECOVER_GUIDE --> SCANNING: Anchor hết hạn (TTL) hoặc cảm biến không khả dụng
    LOCKED --> ARRIVED: Đạt ngưỡng cự ly đích
```

---

## 4. NGHIÊN CỨU GHIM ĐỐI TƯỢNG (OBJECT PINNING) KHI CÓ NHIỀU VẬT THỂ GIỐNG NHAU

### 4.1. Vấn đề hiện tại
Tại [`test_connected_ai_models.py#L562-L565`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py#L562-L565), hệ thống sắp xếp danh sách `matched` theo `(distance_m, -confidence)` và lấy `matched[0]`. Khi có nhiều vật cùng loại (nhiều laptop trên bàn), chỉ cần `distance_m` ước lượng dao động nhẹ là mục tiêu bị nhảy sang vật khác.

### 4.2. Hướng triển khai theo tầng (ưu tiên đơn giản trước)
1. **Bước 1 — Tracking & Pinning ở tầng ứng dụng Python (IoU + Centroid):**
   - Gán `track_id` cho các bbox cùng lớp qua các frame dựa trên IoU và khoảng cách tâm bbox.
   - Hỗ trợ chọn mục tiêu ban đầu theo từ khóa vị trí trong giọng nói (*"bên trái"*, *"bên phải"*, *"ở giữa"*, *"gần nhất"*) hoặc Auto-Pin đối tượng đầu tiên ổn định vào `pinned_track_id`; hỗ trợ lệnh chuyển mục tiêu (*"cái khác"*) hoặc click chọn trực tiếp trên Dashboard.
2. **Bước 2 — Chỉ bổ sung Re-ID / Bù chuyển động IMU nếu đo thấy mất ID:**
   - Nếu thực nghiệm cho thấy camera lia nhanh làm mất `track_id` hoặc quay lại bàn bị nhầm giữa các laptop, mới bổ sung chữ ký ngoại hình (Color Histogram / Feature Embedding), ngữ cảnh vật lân cận hoặc bù dịch chuyển theo góc IMU.

---

## 5. ĐỀ XUẤT BỔ SUNG CORE PYTHON / C++ TỐI ƯU PHẦN CỨNG & RENDER NHANH

### 5.1. Hiện trạng
- [`code/api/echocaree_core.cpp`](file:///g:/Code/nckh-EchoCaree/code/api/echocaree_core.cpp) hiện có xử lý cảm biến (`sensor_process_batch`), median vùng sâu (`depth_roi_median`), và hàng đợi điều phối (`TrafficController`).
- Benchmark hiện có ([`test/benchmarks/benchmark_cpp_vs_python.py`](file:///g:/Code/nckh-EchoCaree/test/benchmarks/benchmark_cpp_vs_python.py)) mới đo hiệu năng xử lý cảm biến và median depth; **chưa có phép đo** cho decode JPEG (`cv2.imdecode`), tiền xử lý ảnh, inference từng model, hay render trên trình duyệt.

### 5.2. Hướng nghiên cứu tối ưu & Mục tiêu giả định cần đo
*(Tất cả mức cải thiện tốc độ là giả thuyết kỹ thuật, cần benchmark trên thiết bị đích trước khi quyết định triển khai).*

1. **Đo profiling từng khâu trước khi viết C++ mới:**
   - Đo thời gian tách biệt cho: `JPEG Decode` $\rightarrow$ `Preprocess (Resize/Normalize)` $\rightarrow$ `YOLOv8` $\rightarrow$ `Medicine` $\rightarrow$ `Currency` $\rightarrow$ `Client Render`.
2. **Tối ưu phần thực sự chiếm thời gian (Bottleneck-driven):**
   - **Backend Inference:** Thử nghiệm chuyển đổi các model `.pt`/`.pth` sang **ONNX Runtime** (tận dụng CUDA/TensorRT nếu có GPU NVIDIA, DirectML trên Windows GPU, hoặc OpenVINO trên CPU Intel) và đo lại FPS/latency so với PyTorch gốc.
   - **C++ Core (`echocaree_core.cpp`):** Nếu profiling cho thấy decode/tiền xử lý hoặc tracking chiếm tỷ trọng lớn, cân nhắc đưa giải mã JPEG (`libjpeg-turbo`), batch preprocess (BGR$\rightarrow$RGB, resize, normalize) hoặc bộ tính IoU/tracker xuống C++.
   - **Web Client (`phone.html` & `dashboard_live.html`):** Nếu render/capture trên điện thoại yếu gây giật UI hoặc trễ Audio, nghiên cứu tách capture sang `OffscreenCanvas` + `Web Worker` và tách lớp hiển thị video khỏi lớp `<canvas>` vẽ bbox trên Dashboard.

---

## 6. LỘ TRÌNH ƯU TIÊN NÂNG CẤP (BACKLOG NGHIÊN CỨU)

1. **Tách phát hiện khỏi quyết định/đọc thông báo:** Mỗi nhánh AI chỉ trả về danh sách detection (`class`, `bbox`, `confidence`, `source`); một bộ điều phối riêng xử lý ưu tiên an toàn, xác nhận theo thời gian và chống lặp thông báo.
2. **Gắn trạng thái tìm kiếm với phiên (`search_id`) và Telemetry:** Bridge chuyển telemetry mới nhất cùng frame vào AI worker; bộ tìm kiếm giữ anchor, trạng thái mất dấu và hết hạn (chỉ dùng heading/steps sau khi kiểm tra chất lượng cảm biến và xử lý mất kết nối).
3. **Đề xuất vùng (ROI Proposal) trước khi phân loại Tiền/Thuốc + Tập Negative:** Phân loại trên ROI ứng viên (kèm fallback khi không có proposal); thu thập dữ liệu negative và đo Precision/Recall, False Positive trên video thực tế trước khi chốt ngưỡng.
4. **Tracking & Pinning ở tầng ứng dụng trước:** Bắt đầu với IoU/centroid tracker + chọn trái/phải/gần nhất; chỉ thêm appearance Re-ID hoặc đưa xuống C++ nếu đo được hiện tượng mất ID trong cảnh thực tế.
5. **Đo trước khi tối ưu phần cứng:** Benchmark đầy đủ từng khâu trên thiết bị đích rồi mới chọn ONNX Runtime / Execution Provider hoặc C++ cho khâu thực sự là nút thắt.

---

## 7. BACKLOG LỖI LOGIC, RỦI RO CHỨC NĂNG & ĐỘ BỀN KỸ THUẬT (RÀ SOÁT BỔ SUNG)

Phần này tổng hợp các lỗi logic xác nhận trực tiếp từ mã nguồn và các điểm rủi ro cần kiểm chứng thêm qua chạy luồng thực tế trong `test/` (xếp ưu tiên xử lý trước các tối ưu phần cứng).

### 7.1. Lỗi logic xác nhận trực tiếp từ code

| # | Vị trí | Mô tả lỗi xác nhận từ code | Tác động |
| :--- | :--- | :--- | :--- |
| **1** | [`fast_geo_search.py#L147-L162`](file:///g:/Code/nckh-EchoCaree/test/geo_search/fast_geo_search.py#L147-L162), [`#L224-L235`](file:///g:/Code/nckh-EchoCaree/test/geo_search/fast_geo_search.py#L224-L235) | **Cache L1 sai tọa độ:** `_grid_key()` làm tròn `lat/lng` đến `0.01°` (~1.1 km) nhưng lưu nguyên `result` (`center`, `distance_m`, danh sách `facilities` lọc theo điểm đầu tiên). | Hai vị trí khác nhau trong cùng ô lưới nhận cùng khoảng cách/danh sách cũ; điểm gần biên ô có thể bị thiếu cơ sở y tế. |
| **2** | [`fast_geo_search.py#L206-L222`](file:///g:/Code/nckh-EchoCaree/test/geo_search/fast_geo_search.py#L206-L222) | **Không vô hiệu hóa Cache L1 sau khi cập nhật SQLite:** Khi truy vấn OSM ghi thêm dữ liệu mới vào SQLite, các key cũ trong `_l1_cache` không bị xóa/invalidate. | Các truy vấn cùng key tiếp tục trả kết quả cũ cho đến khi khởi động lại process. |
| **3** | [`phone_server_bridge.py#L74`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py#L74), [`#L115-L150`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py#L115-L150), [`dashboard_live.html#L223`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/dashboard_live.html#L223) | **Phụ thuộc Dashboard & cảnh báo trùng:** `_ai_worker_loop()` bỏ qua AI khi `len(dashboard_sockets) == 0` (làm voice search/cảnh báo trên điện thoại tê liệt nếu không mở dashboard). Khi mở nhiều dashboard, mọi dashboard đều nhận `AI_DETECTION`, phát âm thanh và gửi `CMD_PROXIMITY_DANGER` (command mà bridge không xử lý), đồng thời worker vẫn gửi `PROXIMITY_ALERT` xuống phone. | Tắc tính năng khi dùng điện thoại độc lập; có nguy cơ cảnh báo lặp khi mở nhiều tab dashboard. |
| **4** | [`phone_server_bridge.py#L100-L150`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py#L100-L150) | **Kết quả frame cũ vẫn phát sau khi hủy tìm kiếm:** Sau `await asyncio.to_thread(_infer, ...)`, bridge kiểm tra `search_id` để bỏ kết quả search cũ nhưng vẫn gửi `AI_DETECTION` và có thể gửi `PROXIMITY_ALERT` từ frame trước lúc hủy. | Hủy search không chặn được toàn bộ cảnh báo phát sinh từ tác vụ đang chạy dở. |
| **5** | [`phone_server_bridge.py#L291-L300`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py#L291-L300) | **Mất kết nối phone không dọn trạng thái phiên:** Khi phone ngắt kết nối, `latest_camera_frame`, `active_search_target` và `current_ai_mode` không được reset. | Frame cũ/trạng thái cũ có thể tiếp tục chạy hoặc hiển thị nhầm trên dashboard. |
| **6** | [`eval_confusion_matrix.py#L24-L29`](file:///g:/Code/nckh-EchoCaree/test/ai_models/eval_confusion_matrix.py#L24-L29) | **Tính sai mẫu số khi ảnh lỗi:** Tăng `total_per_cls[gt] += 1` trước khi kiểm tra `if bgr is None: continue`. | Nếu có ảnh không đọc được, mẫu lỗi bị tính vào tổng số nhưng không cộng vào ma trận, làm sai accuracy. |
| **7** | [`benchmark_cpp_vs_python.py#L33-L65`](file:///g:/Code/nckh-EchoCaree/test/benchmarks/benchmark_cpp_vs_python.py#L33-L65), [`#L107-L109`](file:///g:/Code/nckh-EchoCaree/test/benchmarks/benchmark_cpp_vs_python.py#L107-L109) | **Benchmark C++ vs Python chưa tương đương:** Hàm Python không có logic phát hiện té ngã/chống dội thời gian như C++, và đồng hồ đo C++ bỏ qua chi phí chuyển đổi mảng NumPy sang `ctypes` (`c_double * n`). | Con số speedup chỉ mang tính tham khảo cục bộ, chưa đại diện chi phí thật của pipeline. |
| **8** | [`crawler_thuoc_vietnam.py#L25-L26`](file:///g:/Code/nckh-EchoCaree/test/crawler/crawler_thuoc_vietnam.py#L25-L26) | **Sai lệch đường dẫn lưu dataset:** `REPO_ROOT = Path(__file__).resolve().parent.parent` trỏ về `test/`, nên `REPO_ROOT / "test" / "dataset_thuoc"` thành `test/test/dataset_thuoc`, lệch với vị trí thực tế `test/crawler/dataset_thuoc/`. | Dễ gây nhầm lẫn khi đối chiếu số lượng và đường dẫn dữ liệu crawl. |

### 7.2. Lỗi chức năng có dấu hiệu rõ (cần xác nhận bằng chạy luồng thực tế)
- **Kiểm tra khoảng cách truthy trong [`phone.html#L392`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html#L392):** Dùng `if (msg.distance)` khiến giá trị `0` hợp lệ bị coi là chưa có dữ liệu; cần đổi sang kiểm tra `msg.distance != null && Number.isFinite(msg.distance)`.
- **TTS bất đồng bộ khi hủy search (`phone.html`):** Dù `stopPhoneSearchUI()` ([dòng 555–561](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html#L555-L561)) **có gọi `stopPhoneVoice()`**, các request `fetch("/api/v1/tts?...")` khởi tạo trước thời điểm hủy vẫn có thể trả về sau đó và phát tiếp nếu không có `AbortController` hoặc kiểm tra token phiên.
- **Hướng dẫn "Đi thẳng" chỉ phản ánh góc camera:** `search_target_object()` xác định `straight` chỉ từ `0.35 <= xc <= 0.65` mà chưa xét vật cản chắn ngang trên đường đi.
- **Lọc màn hình trong `detect_medicine()` phụ thuộc hoàn toàn vào YOLO:** Nếu YOLO miss `laptop/monitor/television` ở frame đó, `predict_box_visual_ml(frame_bgr)` vẫn chạy trên toàn khung hình.
- **Chạy trùng YOLO trên cùng frame (`phone_server_bridge.py#L94-L97`):** Khi đang tìm đồ, cả `process_frame_auto()` và `search_target_object()` đều gọi `detect_person_and_obstacles()` độc lập trên cùng một ảnh.
- **Tốc độ xử lý AI thực tế tối đa ~5 FPS:** Client gửi ~13.3 FPS (`75ms/frame`, [`phone.html#L765`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html#L765)) nhưng `_ai_worker_loop()` giới hạn chu kỳ tối thiểu `0.20s` (~5 FPS), chưa tính thời gian inference thực tế.

### 7.3. Điểm chưa tối ưu / Độ bền cần nghiên cứu thêm
- **Nominatim chạy tuần tự trong [`fast_geo_search.py#L76-L94`](file:///g:/Code/nckh-EchoCaree/test/geo_search/fast_geo_search.py#L76-L94):** Gọi tuần tự 3 request với `timeout=4.0` mỗi request (tổng tối đa ~12s khi cache miss), trái với docstring ghi "Parallel Async Gather". Ngoài ra mỗi lần truy vấn SQLite đều mở/đóng connection mới.
- **Bộ test tiền giả lập ([`test_improved_currency.py`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_improved_currency.py)):** Dùng ảnh crop ghép nền nhân tạo với ngưỡng `0.40`; biến `suppressed_faces` chỉ đếm mà không loại candidate, còn `f_margin` không tham gia điều kiện lọc. Kết quả chưa đại diện cho video camera thực tế.
- **Bộ đếm bước chân trên [`phone.html#L966`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html#L966):** Chỉ kiểm tra ngưỡng tức thời `mag > 11.4` với cooldown `300ms`, dễ đếm nhầm khi rung lắc tay $\rightarrow$ chưa đủ tin cậy làm odometry cho Anchor nếu chưa lọc cadence.
- **Hàng đợi phát TTS & ưu tiên cảnh báo:** Cần kiểm tra cơ chế hàng đợi/ngắt giọng nói khi cảnh báo nguy hiểm (`PROXIMITY_ALERT`) xen vào giữa hướng dẫn tìm đồ (`OBJECT_FOUND`).

### 7.4. Thứ tự ưu tiên xử lý tiếp theo
1. Sửa tính đúng đắn của **Cache địa lý** (`fast_geo_search.py`) và **Vòng đời frame/phiên/cảnh báo trùng** (`phone_server_bridge.py`, `phone.html`).
2. Chuẩn hóa **bộ đánh giá & benchmark** (`eval_confusion_matrix.py`, `test_improved_currency.py`, `benchmark_cpp_vs_python.py`, đường dẫn `crawler_thuoc_vietnam.py`).
3. Triển khai các cải tiến AI & Tìm kiếm giọng nói theo lộ trình Mục 6, **đo profiling trước khi tối ưu C++/phần cứng**.

---

## 8. BỔ SUNG YÊU CẦU UI & TRẠNG THÁI ĐÃ FIX BUG TRONG `test/`

### 8.1. Yêu cầu bổ sung: Xóa logic hiển thị số mét trên khung vuông phát hiện vật thể
- **Vị trí:** [`test/phone_simulator_web/dashboard_live.html#L365-L368`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/dashboard_live.html#L365-L368)
- **Thay đổi:** Loại bỏ chuỗi `distStr = box.distance_m ? \` • \${box.distance_m}m\` : ""` khỏi `fullLabel` khi vẽ nhãn trên bounding box (`hudCtx.fillText`), chỉ giữ lại tên nhãn (`tagTitle`) và độ tin cậy (`confStr`) để tránh hiển thị số mét ước lượng chưa hiệu chuẩn trực tiếp trên khung vuông phát hiện vật thể.

### 8.2. Tổng hợp các bản vá đã áp dụng trong `test/`
1. **[`dashboard_live.html`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/dashboard_live.html):** Xóa hiển thị số mét trên khung vuông bounding box; sửa kiểm tra `sr.distance_m` để không bỏ sót giá trị `0`.
2. **[`phone.html`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone.html):** Sửa kiểm tra `msg.distance` dùng `Number.isFinite`; bổ sung `ttsRequestToken` + `AbortController` trong `stopPhoneVoice()` / `speakPhoneVi()` để chặn audio TTS đang fetch dở phát sau khi hủy tìm kiếm.
3. **[`fast_geo_search.py`](file:///g:/Code/nckh-EchoCaree/test/geo_search/fast_geo_search.py):**
   - Sửa Cache L1 chỉ lưu danh sách ứng viên thô (có padding `800m`), tính lại khoảng cách Haversine và lọc/sắp xếp đúng theo tọa độ `(lat, lng, radius_km)` thực tế của từng request.
   - Xóa/vô hiệu hóa `_l1_cache` ngay khi SQLite được cập nhật dữ liệu mới từ OSM.
   - Chạy song song 3 truy vấn Nominatim qua `ThreadPoolExecutor(max_workers=3)`.
4. **[`phone_server_bridge.py`](file:///g:/Code/nckh-EchoCaree/test/phone_simulator_web/phone_server_bridge.py):**
   - Chạy AI worker khi có phone kết nối (`len(phone_sockets) > 0`), không phụ thuộc việc có mở dashboard hay không.
   - Hủy bỏ kết quả frame cũ nếu phone ngắt kết nối hoặc `search_session_id` đã thay đổi trong lúc inference; dọn `latest_camera_frame` và `active_search_target` khi phone ngắt kết nối.
   - Tái sử dụng kết quả YOLO (`_raw_obstacles`) từ `process_frame_auto()` cho `search_target_object()` thay vì chạy YOLO 2 lần trên cùng frame.
5. **[`test_connected_ai_models.py`](file:///g:/Code/nckh-EchoCaree/test/ai_models/test_connected_ai_models.py):**
   - Tách bước thu thập detection khỏi bước ưu tiên `primary_announcement`, thêm `_stabilize_detection()` (Temporal Voting + Hysteresis) cho tiền/thuốc ở Auto Mode.
   - Siết ngưỡng Auto Mode & kiểm tra tỷ lệ hình chữ nhật cho `detect_currency()`; không đưa toàn khung hình vào CNN hộp thuốc ở Auto Mode (chỉ chạy trên ROI ứng viên).
   - Dùng bảng chiều cao tham chiếu `real_heights` cho Pinhole, nâng ngưỡng tìm kiếm YOLO lên `0.26`, thêm IoU Pinning (`_pinned_box` + từ khóa *trái/phải/giữa*) và Visual Anchor phục hồi hướng khi vừa mất dấu.
6. **[`eval_confusion_matrix.py`](file:///g:/Code/nckh-EchoCaree/test/ai_models/eval_confusion_matrix.py) & [`crawler_thuoc_vietnam.py`](file:///g:/Code/nckh-EchoCaree/test/crawler/crawler_thuoc_vietnam.py):** Sửa lỗi đếm mẫu số khi ảnh lỗi trong `eval_confusion_matrix.py` và sửa `REPO_ROOT` / `OUTPUT_BASE` về đúng `test/crawler/dataset_thuoc`.
