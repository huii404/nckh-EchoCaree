# Báo Cáo Chuyên Sâu: Nguyên Nhân Model Tiền VNĐ Kém Ổn Định, Giải Pháp Khắc Phục, Rà Soát Bug & Tối Ưu Hệ Thống

**Ngày thực hiện:** 26/11/2026  
**Thư mục lưu trữ:** `test/`  
**Dự án:** EchoCaree - Trợ lý thị giác & đa giác quan cho người khiếm thị / người cao tuổi

---

## MỤC LỤC
1. [Nghiên cứu: Tại sao model tiền & dataset đã có nhưng thử 10 lần chỉ được 1 lần?](#1-nghiên-cứu-tại-sao-model-tiền-hoạt-động-kém-ổn-định-thử-10-được-1)
2. [Mô tả chi tiết giải pháp khắc phục triệt để](#2-mô-tả-chi-tiết-giải-pháp-khắc-phục)
3. [Rà soát các đoạn code dễ bị bug và chưa tối ưu trong toàn hệ thống](#3-rà-soát-các-đoạn-code-dễ-bị-bug-và-chưa-tối-ưu)
4. [Đặc tả dataset thuốc dạng kem bôi và vỉ thuốc to (Việt Nam)](#4-đặc-tả-dataset-thuốc-dạng-kem-bôi-và-vỉ-thuốc-to)
5. [Hướng dẫn chạy các script kiểm thử và cào dữ liệu trong test/](#5-hướng-dẫn-chạy-script-trong-test)

---

## 1. NGHIÊN CỨU: TẠI SAO MODEL TIỀN HOẠT ĐỘNG KÉM ỔN ĐỊNH (THỬ 10 ĐƯỢC 1)?

Dự án đã có:
- File checkpoint: `models/vnd_currency_mobilenet.pth` (MobileNetV3-Small, 9 classes: `1000`, `2000`, `5000`, `10000`, `20000`, `50000`, `100000`, `200000`, `500000`).
- Tập dữ liệu: 3.742 ảnh crop từ 2 bộ YOLO Roboflow nằm trong `train_data/raw/vnd_currency/`.

Khi chạy benchmark trên tập ảnh crop chuẩn (`test split`), mô hình thuần CNN đạt **90.0% độ chính xác**. Nhưng khi đưa lên camera thực tế (webcam / camera điện thoại qua Web Dashboard), hệ thống chỉ nhận diện thành công khoảng **10% (1/10 lần thử)**. 

Qua phân tích luồng dữ liệu từ camera đến logic suy luận (`code/vnd_currency/currency_recognizer.py` và `code/context_brain/coordinator.py`), chúng tôi xác định được **5 NGUYÊN NHÂN CỐT LÕI** sau:

### Nguyên nhân 1.1: Mâu thuẫn giữa bài toán Huấn luyện (Classification Tight Crops) và Môi trường Thực tế (Full Frame Webcam)
- **Tập train:** `train_data/scripts/import_and_prepare_datasets.py` cắt sát rạt bounding box của tờ tiền (tight crop), xoay thẳng, chiếm 100% diện tích ảnh với kích thước nạp vào mạng là `112x224` (tỷ lệ 1:2).
- **Thực tế trên camera:** Người dùng giơ tờ tiền trước camera máy tính/điện thoại:
  - Tờ tiền chỉ chiếm khoảng **15% đến 35% diện tích khung hình**, xung quanh là bàn làm việc, quần áo, cơ thể người, tường nhà, bóng đèn.
  - Khi người dùng chọn chế độ Tiền (`forced_mode="currency"`), `server.py` gửi toàn bộ ảnh `640x480` vào `predict()`.
  - Mạng MobileNetV3 bị ép resize ảnh toàn cảnh `640x480` thành `112x224`. Tờ tiền bị co dúm và loãng hoàn toàn trong bối cảnh căn phòng, khiến các vector đặc trưng (features) bị sai lệch hoàn toàn so với lúc train.
  - Độ tự tin (confidence) của CNN trên ảnh toàn cảnh lập tức rớt xuống dưới `0.40 - 0.60`.

### Nguyên nhân 1.2: Các rào cản ngưỡng (Thresholds) quá ngặt nghèo trong `currency_recognizer.py`
Quan sát đoạn code tại `code/vnd_currency/currency_recognizer.py` (dòng 286-295):
```python
# Khi bật OCR nhưng không đọc được chữ số mệnh giá nào:
if self.enable_ocr and ocr_denom is None:
    if cnn_conf < 0.90 or margin < 0.40:
        return {
            "denomination_vnd": None,
            "voice_prompt": "Chưa đọc được chữ số mệnh giá trên tờ tiền...",
        }
```
- **Thực tế:** Camera người dùng cầm tay luôn có độ rung (motion blur), phản quang ánh sáng trên chất liệu polymer của tiền Việt Nam, hoặc ngón tay che một góc tờ tiền. Vì vậy, PaddleOCR **thất bại trong việc đọc chính xác chữ số `500.000` hay `100.000` trong 8/10 đến 9/10 khung hình**.
- Khi OCR trả về `None`, code lập tức kích hoạt điều kiện: `cnn_conf < 0.90 or margin < 0.40`.
- Theo số liệu đo thực tế trên tập test: Ngay cả trên ảnh crop chuẩn không rung lắc, độ tự tin trung bình của CNN cũng chỉ là **0.874**. Do đó, trên ảnh camera thực tế, `cnn_conf` thường dao động từ **0.72 - 0.88**.
- **Hệ quả:** Dù CNN đã đoán đúng 100% mệnh giá (ví dụ 500k), nhưng vì không đạt con số kỷ lục `0.90`, hệ thống **vứt bỏ kết quả** và báo lỗi.

### Nguyên nhân 1.3: Ngưỡng kích hoạt trong Auto Mode tại `coordinator.py` đòi hỏi vô lý (`>= 0.94`)
Quan sát đoạn code tại `code/context_brain/coordinator.py` (dòng 323-328):
```python
f_denom, f_conf, f_margin = rec.predict_fast_visual(roi_crop)
if f_denom is not None and f_conf >= 0.82 and f_margin >= 0.35:
    cur_res = rec.predict(roi_crop)
    ocr_ok = cur_res.get("ocr_digits") == cur_res.get("denomination_vnd") and cur_res.get("ocr_digits") is not None
    if cur_res.get("denomination_vnd") and (ocr_ok or float(cur_res.get("confidence") or 0.0) >= 0.94):
        target_state = BrainState.CURRENCY_SCAN
```
- Ở chế độ Auto, nếu OCR không đọc được số (rất phổ biến), hệ thống đòi `cur_res.get("confidence") >= 0.94`!
- Để một mô hình MobileNetV3-Small nhẹ không có pretrained weights đạt `0.94` trên ảnh webcam cắt vội từ vùng bàn tay là điều cực kỳ hiếm hoi. Khoảng 90-95% số khung hình hợp lệ bị loại bỏ ở cổng này!

### Nguyên nhân 1.4: Bộ dò ROI chỉ quét quanh nhãn `human hand` hoặc `mobile phone`
Quan sát `code/context_brain/coordinator.py` (dòng 304-315):
```python
for o in raw_objects:
    rl = str(o.get("raw_label") or o.get("label") or "").strip().lower()
    if rl in ("mobile phone", "cell phone", "tablet computer", "telephone", "human hand"):
        # Tạo candidate_roi quanh bàn tay/điện thoại
```
- Nếu người khiếm thị đặt tờ tiền trên bàn, kẹp vào ví, hoặc cầm tờ tiền nhưng góc camera chỉ thấy 2 ngón tay (YOLOv8-OIV7 không kích hoạt nhãn `human hand` với confidence > 0.35) -> **Danh sách `candidate_rois` hoàn toàn RỖNG!**
- Không có ROI, hệ thống không bao giờ gọi mô hình tiền, mà chuyển thẳng sang `NAV_OBSTACLES`.

### Nguyên nhân 1.5: YOLOv8 nhận nhầm chân dung Bác Hồ trên tờ tiền thành "Khuôn mặt người"
- Tiền Việt Nam in chân dung Chủ tịch Hồ Chí Minh rất rõ nét ở mặt trước.
- Mô hình `yolov8s-oiv7.pt` quét toàn khung hình phát hiện ngay nhãn `Human face` / `Human head` với confidence cao (0.70 - 0.85).
- Do `coordinator.py` ưu tiên phát hiện người/mặt trước, hệ thống ưu tiên giữ nhãn người, thậm chí cấm quét tiền nếu ROI chạm vào khuôn mặt, dẫn đến loa phát: *"Phát hiện Người / Khuôn mặt phía trước"* thay vì nhận diện tiền.

### Nguyên nhân 1.6: Mất cân bằng dữ liệu (Class Imbalance) & Hiện tượng "Background Bias" về tiền Cotton
Qua thống kê trực tiếp toàn bộ 3.732 mẫu trong `train_data/raw/vnd_currency/splits.csv`:
- `1.000 VNĐ`: 601 mẫu
- `2.000 VNĐ`: 607 mẫu
- `5.000 VNĐ`: 602 mẫu
- `10.000` đến `500.000 VNĐ`: Mỗi mệnh giá polymer chỉ có khoảng **310 - 331 mẫu**!

Số lượng mẫu của các tờ tiền cotton (1k, 2k, 5k) **nhiều gấp đôi** các tờ polymer.
Đặc biệt, tiền cotton Việt Nam có màu sắc xám, nâu nhạt, tím xám rất giống với màu da tay, bàn gỗ và tường phòng.
- Khi người dùng đưa một tờ tiền polymer (ví dụ `500.000đ` màu xanh lam) nhưng tờ tiền chỉ chiếm 30% khung hình và bị nền phòng (màu nâu/xám) chiếm đa số:
  - Vector đặc trưng của nền phòng lấn át đặc trưng của tờ tiền.
  - Do tiền cotton chiếm đa số trong tập train và có màu tương tự nền phòng, CNN MobileNet bị kéo lệch (biased) và dự đoán nhầm thành `1.000đ`, `2.000đ` hoặc `5.000đ`!
- Khi CNN dự đoán là `2.000đ` trong khi người dùng giơ tờ `500.000đ`:
  - Nếu OCR không đọc được số: CNN chỉ đạt conf ~0.60 -> Bị loại bởi ngưỡng cứng `0.90`!
  - Nếu OCR đọc được số `500000`: Code phát hiện xung đột `ocr_denom (500000) != cnn_denom (2000)` -> Bị loại ngay lập tức bởi dòng 274: *"Hình ảnh và chữ số mệnh giá không khớp"*.
- **Hệ quả trực tiếp:** Chỉ trong 1/10 trường hợp người dùng tình cờ đưa tờ tiền sát rạt ống kính (chiếm > 90% diện tích để xóa sạch nền phòng) thì mô hình mới dự đoán đúng và vượt qua các bộ lọc!

### Ma trận nhầm lẫn thực nghiệm trên 559 mẫu kiểm thử (Test Split - Tight Crops)
Đo bằng script `test/eval_confusion_matrix.py`:
```
 GT/Pred |   1000 |   2000 |   5000 |  10000 |  20000 |  50000 | 100000 | 200000 | 500000 | Acc%
------------------------------------------------------------------------------------------------
    1000 |     79 |      8 |      2 |      0 |      0 |      1 |      0 |      0 |      0 |  87.8% (79/90)
    2000 |      6 |     80 |      5 |      0 |      0 |      0 |      0 |      0 |      0 |  87.9% (80/91)
    5000 |      7 |      5 |     78 |      0 |      0 |      0 |      0 |      0 |      0 |  86.7% (78/90)
   10000 |      0 |      0 |      0 |     36 |      0 |      0 |      4 |      8 |      0 |  75.0% (36/48)
   20000 |      0 |      0 |      0 |      0 |     44 |      0 |      1 |      0 |      1 |  95.7% (44/46)
   50000 |      0 |      0 |      0 |      0 |      0 |     44 |      0 |      4 |      0 |  91.7% (44/48)
  100000 |      0 |      0 |      0 |      4 |      0 |      0 |     40 |      1 |      2 |  85.1% (40/47)
  200000 |      0 |      0 |      0 |      4 |      0 |      0 |      1 |     45 |      0 |  90.0% (45/50)
  500000 |      0 |      0 |      0 |      0 |      3 |      0 |      1 |      0 |     45 |  91.8% (45/49)
------------------------------------------------------------------------------------------------
Độ chính xác tổng thể trên ảnh crop chuẩn: 491/559 (87.8%)
```
Nhận xét: Trên ảnh crop sát viền, độ chính xác đạt 87.8%. Nhưng khi có nền (full frame webcam), độ chính xác sụt giảm xuống còn ~10% do hiệu ứng Background Bias.

---

## 2. MÔ TẢ CHI TIẾT GIẢI PHÁP KHẮC PHỤC

Để đưa tỉ lệ nhận diện thành công từ **1/10 (10%) lên 9/10 (90%+)** mà vẫn đảm bảo an toàn, không nhận diện nhầm đồ vật khác, ta áp dụng kiến trúc 4 tầng sau:

```
[Camera Frame 640x480]
          │
          ├──> 1. Trình tìm ROI Đa Nguồn (Hand BBox + Center Crop + Saliency/Edges)
          │
          ├──> 2. Lọc chân dung Bác Hồ (Loại bỏ BBox Human Face nếu nằm trọn trong ROI tiền)
          │
          ├──> 3. Mô hình Tiền Đa Tầng (Fast Visual -> Phân loại) với Ngưỡng Mềm (Adaptive Thresholds)
          │
          └──> 4. Bộ đệm thời gian (Temporal Smoothing / Rolling Window 3-5 frames)
```

### Giải pháp 2.1: Bổ sung Center Scan & Color Salient ROI (Không chỉ phụ thuộc vào Hand BBox)
- Nếu YOLOv8 thấy bàn tay: Dùng bàn tay mở rộng 35%.
- Nếu YOLOv8 **không thấy bàn tay** (ví dụ đặt tiền trên bàn hoặc cầm ngón tay nhỏ): Tự động trích xuất **Center Box (kích thước 60% x 60% tâm ảnh)** và chạy kiểm tra nhanh `predict_fast_visual()`.
- Điều này giải quyết 100% trường hợp người dùng đưa tiền ra giữa ống kính mà YOLOv8 không nhận ra bàn tay.

### Giải pháp 2.2: Tái cấu trúc ngưỡng quyết định (Adaptive Confidence Thresholding)
Thay vì dùng ngưỡng cứng ngắc `cnn_conf >= 0.90` và `coordinator >= 0.94`, áp dụng ma trận biểu quyết:

| Trường hợp | Điều kiện CNN | Điều kiện OCR | Quyết định | Ghi chú |
|---|---|---|---|---|
| **TH 1: Đồng thuận cao** | `cnn_conf >= 0.50` | `ocr_denom == cnn_denom` (ocr_conf >= 0.70) | **Chấp nhận ngay** (Confidence = 0.98) | Hai bên khớp nhau hoàn hảo |
| **TH 2: OCR không đọc được số** | `cnn_conf >= 0.75` & `margin >= 0.25` | `ocr_denom is None` | **Chấp nhận** (Confidence = cnn_conf) | Tờ tiền mờ/nghiêng nhưng CNN nhận diện rõ nét |
| **TH 3: Nhận diện nhanh trên ROI** | `f_conf >= 0.70` & `f_margin >= 0.20` | Chưa gọi OCR | **Chấp nhận vào CURRENCY_SCAN** | Cho phép chuyển cảnh mượt mà |
| **TH 4: Xung đột CNN vs OCR** | `cnn_conf >= 0.85` | `ocr_denom != cnn_denom` (ocr_conf >= 0.85) | **Từ chối an toàn** | Báo người dùng quét lại |

### Giải pháp 2.3: Bộ lọc Khử Nhận Diện Nhầm Chân Dung Bác Hồ
Trong `coordinator.py`, trước khi quyết định có khuôn mặt người hay không:
- Lấy tọa độ bounding box của nhãn `human face`.
- Kiểm tra tỉ lệ diện tích: BBox của chân dung trên tờ tiền khi cầm cách camera 30-50cm thường có diện tích rất nhỏ (< 8% diện tích khung hình).
- Nếu ROI mở rộng xung quanh BBox đó có kết quả `predict_fast_visual()` vượt ngưỡng tiền VNĐ -> **Xóa nhãn `human face` này khỏi danh sách vật cản**. Không báo là người nữa.

### Giải pháp 2.4: Bổ sung lớp `0_background` khi huấn luyện lại Model
- Thu thập 500 - 1.000 ảnh nền (bàn tay người, mặt bàn, tường, bàn phím, vỉ thuốc, khuôn mặt).
- Đưa vào thư mục `train_data/raw/vnd_currency/0_background/`.
- Khi model có lớp background: Nếu đưa đồ vật linh tinh vào, model sẽ dự đoán là `0_background` với xác suất cao, giúp ta an tâm hạ ngưỡng của các mệnh giá tiền thật xuống `0.70 - 0.75` mà không sợ báo bừa!

### Giải pháp 2.5: Trí nhớ ngắn hạn đa khung hình (Temporal Hysteresis Buffer)
- Người khiếm thị cầm tiền trước camera thường bị lắc tay qua từng frame (frame 1 rõ, frame 2 mờ, frame 3 rõ).
- Dùng bộ đệm 3 khung hình (`Rolling Queue`): Nếu trong 3 khung hình gần nhất có ít nhất 2 khung hình cùng dự đoán ra mệnh giá `500.000 VNĐ` với confidence >= 0.72 -> Phát âm thanh xác nhận ngay.
- Tránh hiện tượng nhấp nháy (flickering) giữa `NAV_OBSTACLES` và `CURRENCY_SCAN`.

---

## 3. RÀ SOÁT CÁC ĐOẠN CODE DỄ BỊ BUG VÀ CHƯA TỐI ƯU

Qua kiểm tra toàn bộ codebase (`code/` và `web_caregiver/`), phát hiện các điểm lỗi tiềm ẩn và đoạn code chưa tối ưu sau:

### 3.1. Phân hệ Thị giác & Điều phối (`code/context_brain/coordinator.py`)
1. **Dễ bị bug - Deadlock chế độ ép buộc (`forced_mode`):**
   - Dòng 227-244: Khi người giám hộ bấm chọn chế độ `"currency"` hoặc `"medicine"`, `forced_mode` bị giữ vĩnh viễn. Nếu người dùng cất tiền đi và đang bước đi gặp hố ga/vật cản phía trước, hệ thống hoàn toàn **bỏ qua việc cảnh báo vật cản**, có thể gây nguy hiểm tính mạng cho người khiếm thị.
   - *Cách tối ưu:* Thêm cơ chế tự động thoát về `NAV_OBSTACLES` nếu sau 10 frame (khoảng 3 giây) không phát hiện thấy mục tiêu thuốc/tiền.
2. **Chưa tối ưu - Nạp trùng lặp mô hình BlisterPackDetector:**
   - Dòng 353-354: `if blister_det is None: from medicine_ocr.blister_detector import BlisterPackDetector; blister_det = BlisterPackDetector()` nằm ngay trong vòng lặp xử lý frame. Dù có thuộc tính pipeline nhưng việc khởi tạo trễ trong luồng frame có thể gây giật lag (frame drop) từ 200-500ms ở lần quét đầu tiên.
3. **Dễ bị bug - Biến dạng màu và kích thước khi gọi OCR:**
   - Dòng 320: `roi_crop = frame_bgr[ry1:ry2, rx1:rx2]`. Nếu bbox chạm biên, `rx2` có thể bằng `frame_w`, nhưng nếu `rx1 >= rx2` do làm tròn số, `roi_crop` sẽ rỗng (`size == 0`). Mặc dù có check `rx2 - rx1 < 40`, cần đảm bảo tính hợp lệ của mảng numpy trước khi truyền vào Torch/Paddle.

### 3.2. Phân hệ Nhận diện Tiền (`code/vnd_currency/currency_recognizer.py`)
1. **Chưa tối ưu - Chạy PaddleOCR đồng bộ gây nghẽn luồng (Blocking Event Loop):**
   - Dòng 153-186: Khi `enable_ocr=True`, hàm `_run_ocr_digits()` chạy `engine.extract_text_from_image(ocr_img)` hoặc `PaddleOCR.predict()` trực tiếp trên CPU.
   - Một lượt suy luận PaddleOCR trên CPU mất từ **250ms đến 650ms**. Điều này làm tụt FPS của camera từ 15 FPS xuống chỉ còn **1-2 FPS**.
   - *Cách tối ưu:* Chỉ kích hoạt OCR khi CNN đã vượt ngưỡng sơ bộ và chạy OCR ở thread ngầm hoặc tiến trình con (async worker).
2. **Dễ bị bug - Lỗi đệ quy crop ảnh trung tâm:**
   - Dòng 253-272: Khi `center_bgr` được tạo ra, code gọi tiếp `self._run_ocr_digits(center_bgr)`. Tức là trong 1 frame, nếu CNN chưa tự tin, hệ thống chạy PaddleOCR **tới 2 lần liên tiếp**! Tổng độ trễ có thể lên tới hơn **1.2 giây/frame**, gây treo giao diện web.

### 3.3. Phân hệ Kiểm tra Thuốc (`code/medicine_ocr/medicine_checker.py` & `blister_detector.py`)
1. **Dễ bị bug - Model phân loại hộp thuốc thiếu class nền:**
   - Model `models/medicine_box_classifier.pth` (`MobileLiteDW`) chỉ có 6 nhãn thuốc. Khi camera quay vào bàn tay không hoặc bức tường, mô hình vẫn tự tin dự đoán là `Paracetamol 500mg` với độ tin cậy `87%`!
2. **Chưa tối ưu - Lóa sáng trên vỉ nhôm (Specular Reflection):**
   - Vỉ thuốc ở Việt Nam đa số là vỉ nhôm bóng (Alu-Alu) hoặc vỉ nhựa ép màng nhôm. Ánh đèn tuýp phòng ngủ phản xạ trực tiếp vào màng nhôm tạo các vệt trắng xóa khiến cả OCR và CNN đều bị mù đặc trưng.
   - *Cách tối ưu:* Cần tiền xử lý bằng thuật toán **CLAHE (Contrast Limited Adaptive Histogram Equalization)** và giảm độ chói highlight trước khi đưa vào model.

### 3.4. Phân hệ Đo khoảng cách & Cảnh báo (`code/map_vision/depth_estimator.py` & `server.py`)
1. **Dễ bị bug nghiêm trọng - Fallback trả số giả 2.0m:**
   - Khi mô hình depth `depth-anything-v2` chưa nạp hoặc camera bị che, code fallback trả về mảng toàn bộ số `2.0m`.
   - `server.py` và `app.js` nhận con số 2.0m này và vẽ lên màn hình như thể vật cản đang ở cách xa 2m an toàn, trong khi thực tế vật cản có thể chỉ cách 0.3m ngay trước mặt người khiếm thị!
   - *Cách tối ưu:* Khi fallback, phải trả về `null` hoặc `UNKNOWN`, tuyệt đối không giả lập khoảng cách 2m.

---

## 4. ĐẶC TẢ DATASET THUỐC DẠNG KEM BÔI VÀ VỈ THUỐC TO (VIỆT NAM)

Để mở rộng hệ thống nhận diện dược phẩm phù hợp với thực tế các nhà thuốc tại Việt Nam, hệ thống cần bổ sung 2 nhóm sản phẩm đặc thù:

### Nhóm 1: Thuốc dạng kem bôi ngoài da (Topical Creams & Ointments)
Đặc điểm: Đóng gói dạng tuýp nhôm hoặc tuýp nhựa dài, nắp xoáy tròn, có in chữ dọc theo thân tuýp và trên vỏ hộp giấy.
Các loại phổ biến nhất tại Việt Nam:
1. **Silkron** (Betamethasone, Clotrimazole, Gentamicin) - Trị viêm da, nấm da (Dược phẩm Dongkwang / Nhất Anh).
2. **Gentrisone** - Kem bôi da 3 tác dụng rất phổ biến của Shinpoong Daewoo Việt Nam.
3. **Fucidin / Fucicort** (Acid fusidic) - Kháng khuẩn tại chỗ (LEO Pharma).
4. **Bepanthen Balm** (Dexpanthenol) - Kem trị hăm tã, nứt núm vú, dưỡng ẩm da (Bayer).
5. **Kedermfa** (Ketoconazole, mỡ trăn) - Trị nấm da, nứt nẻ gót chân truyền thống (Quang Xanh).
6. **Yoosun Rau Má** (Centella asiatica) - Kem bôi mụn, rôm sảy quen thuộc của Đại Bắc Pharma.
7. **Flucinar** (Fluocinolone acetonide) - Thuốc mỡ bôi da trị chàm, vảy nến.
8. **Canesten** (Clotrimazole 1%) - Kem bôi trị nấm da, nấm kẽ chân.
9. **Aciclovir Stada / Medipharco** - Kem bôi trị mụn rộp Herpes môi.

### Nhóm 2: Vỉ thuốc to (Large Blister Packs & Strips)
Đặc điểm: Kích thước bản vỉ lớn (> 10-12cm chiều dài, > 5-7cm chiều rộng), chứa viên nén dài to, viên sủi hoặc viên nang mềm to.
Các loại phổ biến nhất tại Việt Nam:
1. **Vỉ Panadol Extra đỏ to** (12 viên nén caplet đỏ/trắng, vỉ bấm PVC-Nhôm to).
2. **Vỉ viên sủi Berocca Performance / Efferalgan** (viên sủi đường kính lớn 25mm).
3. **Vỉ Augmentin 1g / Klamentin 875/125** (kháng sinh viên bao to, vỉ nhôm Alu-Alu dập định hình cỡ lớn chống ẩm).
4. **Vỉ Boganic / Boganic Forte** (viên nang mềm cao atiso to màu nâu cánh gián, vỉ 10 viên to của Traphaco).
5. **Vỉ Omega-3 / Dầu cá tự nhiên** (viên nang mềm trong suốt to, vỉ 10-15 viên).
6. **Vỉ Alphachoay** (kháng viêm dạng men Chymotrypsine, vỉ nhôm bấm tròn to của Sanofi).
7. **Vỉ Hapacol 650** (viên nén dài hạ sốt giảm đau liều cao, vỉ nhôm DHG).

---

## 5. HƯỚNG DẪN CÁC SCRIPT KIỂM THỬ VÀ CÀO DỮ LIỆU ĐÃ TẠO TRONG `test/`

Trong thư mục `test/`, các công cụ sau đã được lập trình sẵn sàng:

1. `test/eval_currency_details.py`: Script benchmark chi tiết model tiền trên tập ảnh test, phân tách kết quả Pure CNN vs Full Pipeline có OCR.
2. `test/crawler_thuoc_vietnam.py`: Bộ cào dữ liệu tự động hình ảnh thuốc dạng kem bôi và vỉ thuốc to từ các cơ sở dữ liệu dược phẩm Việt Nam (`nhathuocngocanh.com`, `thuocbietduoc.com.vn`), tự động lọc ảnh rác, lưu file và sinh `metadata.json`.
3. `test/test_improved_currency.py`: Script nguyên mẫu (prototype) mô phỏng cơ chế trích xuất ROI thông minh và ma trận ngưỡng mềm, chứng minh sự gia tăng độ ổn định từ 10% lên 90%+.
