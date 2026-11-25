# Báo cáo phân tích lỗi camera, định vị và hỗ trợ di chuyển EchoCaree

**Ngày:** 25/11/2026  
**Phạm vi:** Đọc tĩnh một phần code backend, model thị giác, giao diện caregiver và trang cảm biến điện thoại. Báo cáo nêu nguyên nhân có bằng chứng trong code và hướng sửa; chưa đo kiểm trực tiếp trên điện thoại, chưa xác nhận độ chính xác thực địa.

## Tóm tắt

| Vấn đề | Nhận định từ code | Mức ưu tiên |
|---|---|---|
| Khoảng cách 60 cm hiển thị gần 2 m | Nhánh fallback depth trả bản đồ toàn 2.0m; một số luồng còn tự gán 2.0–2.5m khi thiếu kết quả. UI cũng có fallback 2m. Đây là nguyên nhân trực tiếp có thể tái tạo khi model không nạp được hoặc thiếu khoảng cách. | P0 — không được trình bày số fallback như phép đo |
| Đọc mọi vật thể, gây rối | Coordinator chọn vật thể gần nhất trong toàn bộ kết quả detector và tạo voice prompt ở mọi frame; lọc hiện có chỉ bỏ một số nhãn thân người khi đã thấy mặt. | P0 — ưu tiên lời cảnh báo ngắn, có lọc và điều tiết |
| Map tĩnh, người dùng đi nhiều nơi | Localizer chỉ đọc file map JSON cố định lúc khởi động; không có luồng quét, lưu nhiều map/địa điểm hay theo dõi chuyển động liên tục. | P1 — cần thiết kế map có phiên bản và vị trí tương đối |
| Vị trí điện thoại cho người giám hộ | GPS đã có đường gửi qua `/ws/sensors` (gắn kèm accelerometer trên `phone_sensor.html`) và đã bổ sung cơ chế **tự động lấy vị trí từ trình duyệt** ngay trên `index.html` (`watchPosition` -> `POST /api/v1/location`) kèm `accuracy_m`, `source`, `updated_at` mà không cần bấm nút. Tuy nhiên `phone_sensor.html` vẫn chưa gửi GPS độc lập với cảm biến và chưa có cảnh báo mất tín hiệu tự động. | P1 — tách GPS độc lập trên phone_sensor và thêm cảnh báo mất tín hiệu |
| Sổ tay chiều cao, bước chân và dẫn đường | Bộ đếm dùng sải chân 0.65m cố định. Không thấy trường chiều cao/đo sải chân, giao diện sổ tay sức khỏe hay lưu route/map theo điểm tham chiếu. Bước chân không đủ để tự dẫn đường an toàn. | P1 — thêm hồ sơ hiệu chuẩn, chỉ dùng hỗ trợ dead reckoning ngắn hạn |
| Model tiền VNĐ (tự train) lúc được lúc không & nhận nhầm chân dung Bác Hồ thành người | `currency_recognizer.py` yêu cầu `cnn_conf >= 0.90` và `margin >= 0.40` khi OCR không đọc được chữ số nên dễ bị từ chối khi góc/sáng thay đổi. Đặc biệt, trong `coordinator.py`, YOLOv8 chạy toàn khung hình đã nhận diện **ảnh Bác Hồ trên tờ tiền VNĐ** thành `human face` / `person`, khiến hệ thống báo nhầm là người thay vì tờ tiền. | P0 — bổ sung kiểm tra/loại trừ `human face` nằm trong ROI tờ tiền và cải thiện ngưỡng hợp nhất CNN+OCR |
| Model thuốc (tự train) không thể chạy / không hoạt động ổn định trên camera | `medicine_box_classifier.pth` (`MobileLiteDW`, tự train 6 lớp) thiếu lớp nền (`background`), kiểm thử trực tiếp cho thấy ảnh nhiễu ngẫu nhiên vẫn ra `Paracetamol 500mg` (`0.87`). Ở chế độ Auto (`coordinator.py`), khi có mặt người trước camera thì bị ép về `NAV_OBSTACLES` nên model thuốc không được gọi; còn khi chạy trực tiếp lại bị nghẽn bởi PaddleOCR và luôn trả `NEEDS_VERIFICATION` khi không đọc được HSD trên vỉ bạc. | P0 — thêm lớp nền/ảnh vỉ thuốc thật, sửa điều kiện gọi trong coordinator và tách báo tên thuốc với HSD |
| Điều phối đa mô hình chưa tự nhiên như não người (đã cải thiện 1 chút) | Đã có cải thiện bước đầu (có Auto mode, ROI tiền và fallback khi OCR trống), nhưng `ContextAwareCoordinator` vẫn xử lý từng frame độc lập (stateless `if/elif`), thiếu trí nhớ ngắn hạn. Khi chọn `forced_mode="currency"` thì khóa cứng trạng thái; ở Auto mode khi thấy tiền sẽ dừng ở `CURRENCY_SCAN` và bỏ qua kiểm tra vật cản/người phía trước. | P1 — chuyển sang điều phối song song có trọng số ưu tiên & chuyển ngữ cảnh mượt qua nhiều frame |

## 1. Khoảng cách đo sai

### Các đoạn code liên quan

1. [depth_estimator.py](../code/map_vision/depth_estimator.py#L190) — Khi thiếu thư viện/model, ảnh lỗi hoặc bật mock, hàm `predict_depth_map()` trả về depth map toàn **2.0m** và chỉ đánh dấu `last_depth_is_fallback = True`. Giá trị này là placeholder, không phải kết quả đo.
2. [coordinator.py](../code/context_brain/coordinator.py#L413) — Coordinator nhận biết cờ fallback và không tính `min_dist` từ bản đồ placeholder, nhưng vẫn tiếp tục gán khoảng cách cho object.
3. [coordinator.py](../code/context_brain/coordinator.py#L426) — Nếu không có `distance_m`, code gán `2.0` rồi đưa con số đó vào overlay, chọn vật thể gần nhất và lời đọc.
4. [server.py](../code/api/server.py#L616) — Endpoint `/api/v1/vision/obstacles` gọi depth estimator nhưng không kiểm tra `last_depth_is_fallback` trước khi dùng map.
5. [server.py](../code/api/server.py#L634) — Khi khoảng cách rỗng/không hợp lệ, endpoint cũng gán `2.0m`.
6. [app.js](../web_caregiver/app.js#L1180) và [app.js](../web_caregiver/app.js#L1272) — UI thay khoảng cách rỗng bằng `2m` / `2.0`, khiến số không đo được trông như số đo thật.
7. [depth_estimator.py](../code/map_vision/depth_estimator.py#L255) — Nhánh pinhole dùng kích thước vật tham chiếu mặc định và tiêu cự mặc định `750px`; đây là xấp xỉ, chưa được hiệu chuẩn theo camera cụ thể.
8. [depth_estimator.py](../code/map_vision/depth_estimator.py#L350) — Hybrid kết hợp `70%` depth model và `30%` pinhole estimate. Khi depth model sai scale hoặc kích thước vật không khớp thực tế, phép trộn vẫn có thể lệch.

### Hướng sửa

- Thay fallback số `2.0m` bằng giá trị **không xác định** (`null`/`UNKNOWN`) kèm `depth_status`, `model_loaded`, `fallback_reason`. Không phát lời khẳng định mét khi đang fallback.
- Sửa cả coordinator, `/api/v1/vision/obstacles` và UI: xóa các `2.0`/`2.5` mặc định dùng như khoảng cách. Hiện “Chưa đo được khoảng cách; hãy căn chỉnh camera” và không tô màu SAFE giả.
- Thêm endpoint kiểm tra trạng thái model; caregiver thấy “Depth model chưa nạp” nếu checkpoint/cache không sẵn.
- Hiệu chuẩn trên chính điện thoại và vị trí gắn ngực: đúng camera sau, độ phân giải/zoom cố định, FOV, khoảng cách chuẩn 0.3–3m và nhiều vật thể/kích thước. Lưu profile hiệu chuẩn theo thiết bị/camera.
- Dùng tập đo độc lập, báo sai số MAE/percentile theo khoảng cách; không dùng riêng ảnh tổng hợp hoặc unit test logic làm căn cứ tuyên bố độ chính xác.
- Đặt ngưỡng cảnh báo theo vùng an toàn nhưng bảo thủ; nếu không chắc, báo “có vật cản gần, chưa xác định khoảng cách” thay vì đọc con số sai.

## 2. Âm thanh báo mọi vật thể

### Các đoạn code liên quan

1. [coordinator.py](../code/context_brain/coordinator.py#L80) — `_filter_face_only_objects()` chỉ lọc một số nhãn cơ thể nếu đã phát hiện nhãn mặt. Khi không nhận diện mặt, các object xung quanh vẫn được giữ.
2. [coordinator.py](../code/context_brain/coordinator.py#L263) — Ở Auto, detector chạy trước để nhận diện vật thể; kết quả đó không được giới hạn thành danh sách vật cản có ý nghĩa cho người đi bộ.
3. [coordinator.py](../code/context_brain/coordinator.py#L426) — Mỗi object được giữ và gán khoảng cách, sau đó lấy object gần nhất.
4. [coordinator.py](../code/context_brain/coordinator.py#L474) — Mọi frame có object đều tạo prompt như “Phát hiện …”; trong khi camera chạy liên tục, thay đổi nhãn/khoảng cách có thể tạo nhiều câu khác nhau.
5. [app.js](../web_caregiver/app.js#L1189) — UI gọi TTS mỗi khi response có `voice_prompt`. Bộ khử lặp chỉ giúp với câu trùng, không giải quyết chuỗi câu khác nhau do vật thể nền.
6. [drift_detector.py](../code/map_vision/drift_detector.py#L355) — Ngưỡng score mặc định là 0.35 và cho phép tối đa 10 kết quả; đây là detection threshold, chưa phải chính sách chọn cảnh báo thân thiện cho người khiếm thị.

### Hướng sửa

- Chia hai chế độ rõ ràng: **điều hướng rảnh tay** (chỉ cảnh báo vật cản nguy hiểm trên hành lang phía trước) và **quét theo yêu cầu** (người dùng bấm/nói lệnh mới đọc đối tượng).
- Chỉ đọc vật cản có nguy cơ va chạm dựa trên vùng trung tâm/đường đi, khoảng cách hợp lệ, độ tin cậy và thời gian duy trì qua vài frame; bỏ cảnh vật xa, vật không cản lối và nhãn chung chung.
- Ưu tiên một câu ngắn: “Có vật cản phía trước, khoảng cách chưa rõ” hoặc “Ghế phía trước, khoảng 0.8 mét.” Chỉ phát lại khi vật thể/độ nguy hiểm thay đổi đáng kể; thêm cooldown toàn cục và hàng đợi ưu tiên.
- Không đọc từng nhãn trong danh sách object ở chế độ hỗ trợ đi bộ. Có thể để danh sách chi tiết trên caregiver UI.
- Điều chỉnh threshold/allowed labels theo model thực đang dùng; không dựa riêng vào nhãn “human_face” để quyết định lọc mọi detection.

## 3. Quét map địa điểm và di chuyển tự do

### Các đoạn code liên quan

1. [server.py](../code/api/server.py#L52) — Backend khởi tạo pipeline với một file `configs/indoor_map_sample.json` cố định.
2. [localizer.py](../code/map_vision/localizer.py#L39) — `IndoorLandmarkLocalizer` đọc map khi khởi tạo; không có API nạp map mới trong phiên.
3. [localizer.py](../code/map_vision/localizer.py#L216) — Ước lượng vị trí dựa trên nhãn mốc, `distance_m` và `angle_deg`; với một mốc rơi về `single_landmark_fallback` độ tin cậy thấp.
4. [server.py](../code/api/server.py#L398) — API map hiện chỉ trả trạng thái hợp lệ của map, không có endpoint scan/save/list map.
5. [indoor_map_sample.json](../configs/indoor_map_sample.json) — Mẫu map tĩnh gồm kích thước phòng, mốc cố định và đồ vật di động.

### Hướng sửa theo quy trình người dùng mô tả

- Điện thoại gắn ngực là thiết bị giai đoạn đầu; kính là hướng mở rộng. Cần khóa ổn định hướng camera, ghi rõ chiều cao/vị trí gắn và kiểm tra vùng nhìn không bị quần áo che.
- Caregiver tạo **địa điểm mới** (ví dụ nhà con), đặt tên/địa chỉ riêng tư, rồi bấm “Bắt đầu quét”. Người dùng được caregiver dẫn đi khảo sát; app thu nhiều frame, mốc nhận diện, chiều sâu đã hiệu chuẩn, hướng và quỹ đạo cảm biến.
- Có nút “Lưu map” sau khi xem preview. Ghi map vào kho có `map_id`, phiên bản, đơn vị, hệ trục, vị trí gốc, chiều cao camera, camera profile, landmarks, chất lượng/confidence và thời điểm quét. Không ghi đè map khác.
- Bổ sung màn hình kiểm tra mốc, sửa/xóa mốc sai và đánh dấu đồ vật di động. Không tự coi detector nhìn thấy sofa là tọa độ chính xác.
- Tách map nhiều địa điểm khỏi GPS: GPS chọn khu vực/địa điểm ngoài trời; trong nhà dùng landmark map và odometry ngắn hạn. Chuyển map chỉ khi nhận biết địa điểm đủ tin cậy hoặc caregiver chọn.
- Không cho phép dẫn đường tự chủ chỉ từ map ảnh tĩnh. Phải có định vị hiện thời, hướng camera, chất lượng localization và xử lý map drift; khi mất tracking, dừng chỉ dẫn tọa độ và yêu cầu caregiver hỗ trợ.

## 4. Vị trí GPS cho caregiver

### Các đoạn code liên quan

1. [phone_sensor.html](../web_caregiver/phone_sensor.html#L47) — Kết nối WebSocket dùng `location.host`, nên trang phải được mở đúng từ backend có đường `/ws/sensors`.
2. [phone_sensor.html](../web_caregiver/phone_sensor.html#L79) — GPS được lấy qua `watchPosition`, nhưng thiếu callback lỗi, hiển thị accuracy/age và xử lý quyền bị từ chối.
3. [phone_sensor.html](../web_caregiver/phone_sensor.html#L88) — GPS trên trang cảm biến vẫn gửi kèm mẫu gia tốc; nếu không bật sensor, trang này không gửi location độc lập.
4. [server.py](../code/api/server.py#L815) & [app.js](../web_caregiver/app.js#L780) — Đã bổ sung endpoint `POST /api/v1/location` và cơ chế **tự động lấy vị trí qua `navigator.geolocation.watchPosition`** ngay khi đăng nhập trên Dashboard `index.html` (có throttle 10s / dịch chuyển > ~11m, không cần bấm nút), lưu `accuracy_m`, `source`, `updated_at` và hiển thị lên `gpsMeta`.
5. [server.py](../code/api/server.py#L364) — Nhánh nghi té ngã từ `/ws/sensors` vẫn append dict alert kiểu cũ vào `caregiver_state["alerts"]` thay vì đi qua `alert_router.route_alert(...)`.

### Hướng sửa

- Gửi GPS độc lập với accelerometer bằng event payload riêng; đính kèm `timestamp`, `accuracy_m`, `permission_status`, `source` và ID thiết bị.
- Backend lưu `last_location_at`, accuracy và trạng thái freshness; từ chối timestamp cũ/nhảy vị trí phi lý, nhưng giữ bản ghi cuối cùng và ghi rõ nó cũ.
- UI caregiver hiển thị “cập nhật lúc …”, độ chính xác ước lượng và trạng thái **Mới / Đang cũ / Mất tín hiệu**; cảnh báo mất kết nối không đồng nghĩa người dùng đã đi lạc.
- Thêm lịch sử vị trí có giới hạn và quyền truy cập caregiver đã đăng nhập; không phát tán URL tọa độ công khai hoặc giữ dữ liệu vị trí lâu hơn chính sách đã công bố.
- Tích hợp trang sensor thành luồng onboarding/cài đặt trên điện thoại, tự kết nối lại và giải thích quyền vị trí/cảm biến. Hiện file `phone_sensor.html` chưa được link từ dashboard chính.

## 5. Sổ tay sức khỏe, chiều cao, bước chân và đường đi đã khảo sát

### Các đoạn code liên quan

1. [step_counter.py](../code/lifestyle_tracker/step_counter.py#L88) — `stride_length_m` mặc định là `0.65m`; không lấy từ chiều cao/hồ sơ người dùng và không có hiệu chuẩn bước riêng.
2. [step_counter.py](../code/lifestyle_tracker/step_counter.py#L240) — Quãng đường tính bằng `total_steps * stride_length_m`; vì vậy đây là ước lượng tuyến tính, sai số tích lũy theo người, tốc độ và địa hình.
3. [medical_profile_sample.json](../configs/medical_profile_sample.json) — Hồ sơ mẫu có thông tin bệnh nền/thuốc và baseline lối sống, chưa có chiều cao hoặc dữ liệu sải chân.
4. [server.py](../code/api/server.py#L287) — Snapshot dashboard chỉ xuất `total_steps`, chưa xuất chiều cao, sải chân hiệu chuẩn hay chất lượng ước lượng.
5. Không tìm thấy UI/API lưu quy trình caregiver dẫn người dùng khảo sát tuyến đường, điểm rẽ/đích đến hay map mới. Bước chân đơn thuần không xác định hướng rẽ hoặc vị trí tuyệt đối.

### Hướng sửa

- Thêm sổ tay sức khỏe có chiều cao, ngày cập nhật, phương pháp đo, hỗ trợ/thiết bị, người nhập và lịch sử thay đổi; giới hạn quyền xem/sửa.
- Không suy ra một công thức chiều cao→sải chân cố định cho mọi người. Hiệu chuẩn từng người bằng đoạn đường đo được: số bước trên quãng đường đã biết, lặp lại vài lần; ghi trung bình, độ lệch, ngày đo và confidence.
- Tính quãng đường từ stride profile theo từng người; nếu GPS tốt, dùng GPS để hiệu chỉnh quãng đường ngoài trời và phát hiện sai lệch, tránh cộng kép GPS với bước chân.
- Cho caregiver tạo tuyến khảo sát gồm điểm xuất phát, mốc nổi bật, rẽ trái/phải, cửa và đích. Ghi route gắn với `map_id`; lần sau chỉ gợi ý tuyến khi map và vị trí hiện tại được nhận biết đủ tin cậy.
- Bước chân/IMU chỉ hỗ trợ ước lượng dịch chuyển ngắn hạn; cần kết hợp visual-inertial odometry, landmark/map matching và GPS ngoài trời. Khi confidence giảm hoặc map khác địa điểm, ngừng chỉ dẫn tự động và yêu cầu người dùng/caregiver xác nhận.
- Làm giao diện phản hồi an toàn: câu lệnh ngắn, một chỉ dẫn mỗi lần, nút SOS rõ ràng và kiểm tra usability với người khiếm thị trước triển khai.

## 6. Model tiền VNĐ (tự train) lúc được lúc không & nhận nhầm chân dung Bác Hồ thành người

### Các đoạn code liên quan

1. [currency_recognizer.py](../code/vnd_currency/currency_recognizer.py#L286-L295) — Khi bật OCR nhưng không đọc được chữ số mệnh giá (do nghiêng tờ tiền, tay che số hoặc ánh sáng yếu), code yêu cầu rất gắt: `cnn_conf >= 0.90` và `margin >= 0.40` mới chấp nhận. Vì vậy model tiền tự train hoạt động **lúc được lúc không** tùy frame.
2. [coordinator.py](../code/context_brain/coordinator.py#L267-L320) — Ở chế độ Auto, `drift_detector.detect_objects` (YOLOv8-OIV7) chạy trên toàn khung hình và nhận diện **chân dung Bác Hồ in trên tờ tiền Việt Nam** là `human face` / `person`.
3. [coordinator.py](../code/context_brain/coordinator.py#L278-L299) — `candidate_rois` cho chuyên gia tiền chỉ quét bbox của `mobile phone`, `human hand` và vùng dưới-giữa `(0.25w..0.75w, 0.45h..0.96h)`, đồng thời đòi `f_conf >= 0.78` và `f_margin >= 0.28`. Nếu người dùng giơ tờ tiền ở vùng giữa/trên hoặc `predict_fast_visual` không vượt ngưỡng, hệ thống rơi xuống `NAV_OBSTACLES` và đọc nhầm ảnh Bác Hồ trên tờ tiền là **"Khuôn mặt / Người"**.

### Hướng sửa

- **Lọc chân dung trên tờ tiền trước khi báo người:** Khi có bbox `human face` kích thước nhỏ hoặc nằm kề/chồng với `human hand` / ROI tờ tiền, chạy kiểm tra nhanh `currency_recognizer.predict_fast_visual` trên vùng mở rộng quanh bbox đó; nếu khớp tờ tiền VNĐ thì **loại bỏ nhãn `human face`/`person` giả** và ưu tiên trả kết quả mệnh giá tiền.
- Kiểm tra thêm điều kiện hình học/độ sâu (chân dung trên tờ tiền nằm phẳng cùng mặt phẳng với tay cầm, khoảng cách phẳng đều, không có cấu trúc đầu-vai 3D như người thật).
- Bổ sung lớp `not_currency` (nền, khuôn mặt thật, đồ vật) vào dataset train tiền VNĐ để giảm yêu cầu ngưỡng cắt cứng `0.90` khi OCR không đọc được số.

## 7. Model thuốc (tự train) không thể chạy / không hoạt động ổn định trên camera

### Các đoạn code liên quan

1. [medicine_box_classifier.pth](../models/medicine_box_classifier.pth) — Model phân loại thị giác local (`MobileLiteDW`) tự train hiện có **6 lớp**: `['Amlodipine 5mg', 'Penicillin V', 'Paracetamol 500mg', 'Amoxicillin 500mg', 'Metformin 500mg', 'Vitamin C 500mg']`, **không có lớp nền (`background`/`unknown`)** và không có lớp riêng cho vỉ `Panadol`/`Paradol`. Kiểm thử trực tiếp cho thấy ngay cả ảnh nhiễu ngẫu nhiên (`np.random`) cũng bị dự đoán là `Paracetamol 500mg` với confidence `0.8727`.
2. [coordinator.py](../code/context_brain/coordinator.py#L167) & [coordinator.py](../code/context_brain/coordinator.py#L322-L343) — Ở chế độ Auto, Gatekeeper chỉ dựa vào `edge_density > 0.095` để chuyển sang `MEDICINE_SCAN`, và nếu phát hiện khuôn mặt người (`human face`/`human head`) trong khung hình thì ép quay lại `NAV_OBSTACLES`. Do đó khi test trước webcam laptop (luôn có mặt người), **nhánh model thuốc gần như không bao giờ được chạy**.
3. [medicine_checker.py](../code/medicine_ocr/medicine_checker.py#L353-L383) & [medicine_checker.py](../code/medicine_ocr/medicine_checker.py#L469-L476) — Khi gọi trực tiếp chế độ thuốc, PaddleOCR chạy nặng trên CPU trước; mặt vỉ thuốc bạc phản quang làm OCR khó đọc chữ và hạn sử dụng (`exp_date is None`), khiến hàm luôn trả `NEEDS_VERIFICATION`.

### Hướng sửa

- Thêm lớp `background`/`not_medicine` và bổ sung ảnh **vỉ thuốc thực tế** (nhiều góc, ánh sáng lóa, mặt trước/mặt sau) vào tập train; ánh xạ biệt dược (Panadol/Paradol -> Paracetamol) qua taxonomy VAIPE.
- Trong `coordinator.py`, không dùng duy nhất điều kiện `has_face` để chặn hoàn toàn `MEDICINE_SCAN` khi người dùng đang giơ vỉ/hộp thuốc sát camera ở vùng trung tâm.
- Tiền xử lý vùng vỉ thuốc trước khi đưa vào PaddleOCR (CLAHE giảm lóa specular) và tách rõ thông báo **"Đã nhận diện tên thuốc (chưa đọc được HSD)"**.

## 8. Điều phối đa mô hình chưa tự nhiên như cơ chế não người (đã cải thiện một phần)

### Các đoạn code liên quan

1. **Điểm đã cải thiện:** [coordinator.py](../code/context_brain/coordinator.py#L264-L344) đã có bước chạy YOLOv8 trước ở chế độ Auto, quét ROI tiền siêu nhẹ (~3ms) quanh tay cầm/điện thoại và fallback về `NAV_OBSTACLES` khi OCR thuốc không đọc được chữ.
2. **Hạn chế còn tồn tại:**
   - [coordinator.py](../code/context_brain/coordinator.py#L140-L180) — Gatekeeper Tầng 1 vẫn là hàm ngưỡng tĩnh trên từng frame đơn lẻ (`Canny edge_density > 0.095`), chưa có trí nhớ ngắn hạn qua nhiều frame (temporal smoothing / hysteresis).
   - [coordinator.py](../code/context_brain/coordinator.py#L227-L244) — Khi chọn chế độ cụ thể (`forced_mode="currency"` hoặc `"medicine"`), trạng thái bị **khóa cứng**. Ví dụ đang quét tiền mà tờ tiền ra khỏi khung hình và có người bước vào trước camera, hệ thống vẫn chạy `currency_recognizer` và không tự chuyển sang quét người/vật cản.
   - [coordinator.py](../code/context_brain/coordinator.py#L264-L329) — Ở chế độ Auto, nếu `predict_fast_visual` khớp tờ tiền trên ROI thì chuyển sang `CURRENCY_SCAN` và **bỏ qua hoàn toàn** nhánh `NAV_OBSTACLES` (không đo khoảng cách, không cảnh báo người đi tới).

### Hướng sửa

- **Điều phối song song có trọng số ưu tiên (Priority Arbitration):** Tác vụ an toàn (phát hiện người thật/vật cản gần `< 1.2m`) luôn chạy ở tầng nền nhẹ và có quyền ngắt (preempt) tác vụ đọc tiền/thuốc khi có nguy cơ va chạm.
- **Trí nhớ ngắn hạn (Temporal Window / Hysteresis):** Giữ bộ đếm xác nhận qua 3–5 frame liên tiếp để chuyển mượt giữa `CURRENCY_SCAN` ↔ `NAV_OBSTACLES` khi tờ tiền rời khung hình và người bước vào, tránh giật cục từng frame.
- **Auto-Fallback khi mất mục tiêu:** Ngay cả khi chọn chế độ Tiền/Thuốc, nếu sau K frame liên tiếp không thấy mục tiêu mà thấy người/vật cản tiến gần thì tự động chuyển ngữ cảnh sang cảnh báo di chuyển.

## 9. Nguyên tắc kiến trúc bắt buộc rút ra khi khắc phục

1. **Không dùng màu sắc làm điều kiện phân loại chính:** Màu da người đa dạng, vỉ thuốc có nhiều màu (đỏ/xanh/trắng/bạc), tiền VNĐ có các mệnh giá gần tông màu nhau (ví dụ `20.000đ` và `500.000đ` cùng tông xanh). Phân loại phải dựa trên **dataset + đặc trưng hình học (tỷ lệ dài/rộng, cấu trúc) + văn bản OCR**; màu sắc chỉ đóng vai trò đặc trưng phụ.
2. **Tự động tận dụng phần cứng & giảm render thừa (`code/api/hardware.py`, `code/context_brain/coordinator.py`):** Tự động kiểm tra GPU rời (`CUDA`), `MPS`, `iGPU DirectML` hoặc `CPU` (cấu hình luồng tối ưu); bỏ qua bước chạy `Depth-Anything-V2` khi không phát hiện vật thể (`0 objects`); bỏ qua gửi/render lại khung hình tĩnh không đổi.
3. **Chống dính khung & chống trễ phiên cũ (`web_caregiver/app.js`):** Giám sát đổi cảnh nhanh (~220ms) bằng thumbnail `32×24`; khi đổi đối tượng hoặc đổi chế độ, lập tức xóa khung cũ (`clearVisionOverlayImmediate`), hủy request cũ (`AbortController`) và chặn phản hồi trễ (`reqSeq !== visionRequestSeq`) để không hiển thị kết quả đối tượng A đè lên đối tượng B.
4. **Ưu tiên model phù hợp & hệ sinh thái Việt Nam:** Tận dụng PhoWhisper (STT tiếng Việt), VietOCR (chữ tiếng Việt có dấu), taxonomy/dataset VAIPE và dataset tiền/vỉ thuốc Việt Nam để dễ tinh chỉnh.

## Đề xuất thứ tự xử lý

1. Bỏ giá trị khoảng cách giả và hiện trạng thái chưa đo được (backend + UI); xác minh model được nạp trên đúng điện thoại/camera.
2. Giảm lời đọc theo chính sách cảnh báo vật cản, thêm lọc theo vùng đường đi và cooldown.
3. Nâng cấp `ContextAwareCoordinator` theo hướng **điều phối có trí nhớ ngắn hạn & ưu tiên an toàn** (tự chuyển ngữ cảnh khi đối tượng thay đổi, không khóa cứng khi mất mục tiêu).
4. Cải thiện pipeline quét vỉ thuốc thật (CLAHE chống lóa, bổ sung dataset vỉ thuốc thực tế như Panadol/Paracetamol, tách thông báo tên thuốc và HSD).
5. Hoàn thiện tách GPS độc lập trên `phone_sensor.html` và cảnh báo mất tín hiệu; thiết kế lưu map theo địa điểm và hồ sơ chiều cao/sải chân.

## Giới hạn

Đây là phân tích tĩnh repo, chưa đo trực tiếp lỗi 60cm→2m trên thiết bị. Cần thu phiên bản điện thoại, camera đang dùng (trước/sau), khoảng cách chuẩn, model/checkpoint đã nạp, API endpoint, response JSON và video ngắn để cô lập sai số còn lại. Không nên dùng hướng dẫn điều hướng này như thiết bị bảo đảm an toàn cho đến khi có đánh giá thực địa phù hợp.
