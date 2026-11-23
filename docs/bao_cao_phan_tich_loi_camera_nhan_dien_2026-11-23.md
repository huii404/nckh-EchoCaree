# Báo cáo rà soát logic camera và nhận diện

**Ngày:** 23/11/2026  
**Phạm vi:** đọc tĩnh code camera, điều phối, nhận diện vật thể/thuốc/tiền, pipeline dữ liệu và tài liệu liên quan.  
**Mục đích:** cung cấp danh sách nguyên nhân có thể tái hiện/kiểm chứng cho lượt sửa tiếp theo. Báo cáo không tuyên bố đã đo độ chính xác ngoài đời.

## Tóm tắt

Các trọng số có mặt trong workspace không đảm bảo đầu vào production phù hợp với dữ liệu train, nhãn đúng, hoặc việc gọi đúng nhánh. Các nguyên nhân ưu tiên cao nhất:

1. Auto camera phân loại ngữ cảnh bằng mật độ cạnh đơn lẻ; nhãn/text dày kích hoạt nhánh thuốc, trong khi nhánh tiền chỉ được thử ở ROI cố định và có điều kiện lọc mạnh.
2. Live camera gửi ảnh 640×480 với tỷ lệ cố định làm méo ảnh dọc; overlay không bù `object-fit: contain`, nên khung có thể lệch kích thước/vị trí.
3. Không có tracker/lọc thời gian cho bbox; request mỗi 1.2 giây và inference lâu tạo khung nhảy, biến mất rồi xuất hiện.
4. Thuốc: OCR thật chỉ chạy PaddleOCR; VietOCR không tham gia inference. Model ảnh là classifier bao bì, không đọc tên thuốc/hạn dùng. Tài liệu mô tả kết quả mạnh hơn khả năng đã thể hiện trong code.
5. Tiền: auto mode chỉ kiểm tra vài ROI sau YOLO và có ngưỡng CNN cao; camera không có detector tờ tiền riêng. Ảnh đầy đủ lại bị resize giới hạn cạnh trước OCR/CNN.

## Phát hiện chi tiết

### P0 — Auto gatekeeper có thể đưa ảnh vào sai tác vụ

- **Vị trí:** `code/context_brain/coordinator.py` L143–176; L259–321.
- **Ngắn:** L157–169 dùng `edge_density > 0.095` để chọn `MEDICINE_SCAN`. L172–175 mặc định mọi trường hợp khác thành `NAV_OBSTACLES`. Không có nhánh auto trực tiếp chọn tiền tại gatekeeper.
- **Dài:** trong `process_continuous_frame`, L269–312 dò tiền chỉ trên bbox điện thoại/tay YOLO và một vùng dưới-giữa cố định; yêu cầu CNN `conf >= 0.78`, `margin >= 0.28`, sau đó vẫn phải qua `predict()`. Ảnh tờ tiền ở góc/ngoài ROI, cầm không có tay được detect, hoặc confidence thấp sẽ không vào nhánh tiền. Mặt tiền có nhiều chữ/viền có thể đẩy gate sang thuốc; ảnh nhiều texture trong nhà cũng có thể vượt threshold.
- **Tác động:** cảm giác model đa dạng nhưng auto mode không gọi model đúng đối tượng; false negative/nhầm mode có thể đến từ logic định tuyến chứ không phải weights.
- **Hướng sửa:** bỏ suy luận mode từ edge density đơn độc. Dùng lựa chọn mode do UI/voice làm nguồn ưu tiên; nếu auto là yêu cầu, dùng detector vùng vật thể thuốc/tiền riêng hoặc chạy các bộ lọc nhẹ cạnh tranh trên crop, có trạng thái hysteresis và tiêu chí confidence được đo trên validation thực tế. Đưa ROI tờ tiền theo detector thay vì giả định vị trí.

### P0 — Tiền có mismatch giữa dữ liệu/model và luồng nhận diện

- **Vị trí:** `code/context_brain/coordinator.py` L269–312; `code/vnd_currency/currency_recognizer.py` L80–112, L155–242; `code/vnd_currency/train_currency.py` L464–530.
- **Ngắn:** `predict_fast_visual` cần model checkpoint để hoạt động; khi thiếu model trả `(None, 0, 0)` và auto không có nhánh thay thế. Auto chỉ dùng detector chung để tạo một số ROI, không có detector banknote.
- **Dài:** `train_currency.py` tạo/sử dụng splits theo class folder ở L464–494 và ghi `class_names`, normalization, input size vào checkpoint ở L527 trở đi. `predict()` làm OCR trên ảnh đã giới hạn max cạnh 640, rồi center crop 65% (L181–206 trong `currency_recognizer.py`). Cần đối chiếu checkpoint `class_names` thực tế và provenance của ảnh với các claim ở changelog: changelog nói 9 mệnh giá và 7.324 ảnh, trong khi README còn ghi 6 mệnh giá; `VALID_VND_DENOMINATIONS` đã có 9 nhưng regex/auto acceptance/đánh giá phải cùng contract.
- **Tác động:** vật thể ngoài ROI không được xem xét; OCR chữ nhỏ dễ mất sau resize; chi tiết cắt giữa có thể bỏ mất mệnh giá nằm lệch; tài liệu và runtime dễ lệch số lớp.
- **Hướng sửa:** kiểm tra manifest/hash và `class_names` checkpoint; chuẩn hóa danh sách denomination ở một nguồn; kiểm thử trên từng ảnh gốc camera, hai mặt, nhiều tỷ lệ/crop, làm OCR trên ROI được detect và chạy detector tờ tiền độc lập trong auto.

### P0 — Pipeline thuốc không phải OCR đa backend/nhận dạng tên bằng classifier

- **Vị trí:** `code/medicine_ocr/ocr_engine.py` L222–269; `code/medicine_ocr/medicine_checker.py` L203–238, L342–379; README.md bảng L20.
- **Ngắn:** OCR inference luôn gọi `self.ocr.predict(img)` (L250–260). `use_vietocr` chỉ phát hiện package/config và đổi chuỗi `backend_used` thành `vietocr+paddle` ở L236–269; không có call VietOCR để nhận dạng. Đây là sai lệch chức năng/tài liệu.
- **Dài:** khi OCR không ra tên hoặc confidence thấp, `medicine_checker.py` L361–379 gọi classifier ảnh. `predict_box_visual_ml` trả class name và confidence (L203–238); code sau đó gán class name thành `detected_name` nhưng classifier chỉ được train bằng 6 lớp bao bì tổng hợp/đặc trưng sản phẩm, không trích xuất tên in trên hộp. Classifier không cung cấp expiry. External API mặc định tùy cấu hình, không đảm bảo bật. Vì vậy kết quả thuốc thật, tên và HSD chưa được bảo đảm bằng model ảnh.
- **Tác động:** OCR thất bại có thể biến nhãn loại bao bì thành tên thuốc; HSD thiếu sẽ trả `NEEDS_VERIFICATION` (an toàn hơn nhưng bị nhìn như nhận diện kém). Một confidence OCR trung bình trên toàn ảnh cũng có thể thấp vì nhiều dòng nền/không liên quan.
- **Hướng sửa:** gọi VietOCR thực sự hoặc bỏ claim; phân biệt rõ `package_class` với `medicine_name`; không dùng classifier bao bì để thay thế tên thuốc. Crop/deskew vùng nhãn và HSD, trả confidence riêng từng trường. Dùng ảnh thật theo lô thuốc và split theo sản phẩm/nguồn, không random split các biến thể cùng ảnh gốc.

### P1 — Ảnh camera bị kéo méo trước inference

- **Vị trí:** `web_caregiver/app.js` L648–672.
- **Ngắn:** L655–660 đặt `w=min(640, videoWidth)` và `h=min(480, videoHeight)` độc lập rồi `drawImage(video,0,0,w,h)`. Ví dụ camera 1280×720 thành 640×480, tỷ lệ 16:9 bị bóp thành 4:3.
- **Tác động:** vật thể/ chữ đổi hình dạng; tiền polymer vốn tỷ lệ ngang bị méo; bao bì và OCR có thể giảm chất lượng. Backend xử lý ảnh này như ảnh bình thường, không biết phép biến đổi.
- **Hướng sửa:** scale đồng nhất theo `min(maxW/videoWidth,maxH/videoHeight)` và giữ đúng tỷ lệ nguồn. Đồng bộ metadata tỷ lệ/crop giữa canvas hiển thị và ảnh gửi.

### P1 — Bbox giật và không khớp khung camera

- **Vị trí:** `web_caregiver/app.js` L613–644, L648–676, L779–797; `web_caregiver/index.html` L183–191.
- **Ngắn:** `drawOverlayBoxes` xóa toàn bộ canvas và vẽ bbox mới ngay mỗi lần response; không có tracking/smoothing/interpolation. Auto request theo `setInterval(...,1200)` và bỏ frame trong lúc request trước đang chạy. Tần suất hiển thị thực tế là `max(1/1.2s, thời gian inference)`.
- **Dài:** video `object-fit: contain` trong stage L187–190 tạo letterbox khi tỷ lệ video khác stage. Canvas overlay phủ toàn stage và chuẩn hóa trực tiếp x/y/w/h theo kích thước canvas (`app.js` L613–620), không tính vùng video thực sau contain. Mọi bbox sẽ lệch hoặc co giãn theo mức letterbox. Canvas được set width/height mỗi lần vẽ, việc này reset context và có thể gây nhấp nháy; vị trí chưa dùng DPR.
- **Tác động:** bbox rung do detector frame-to-frame, nhảy theo chu kỳ lấy mẫu và sai vị trí do layout. Đây là vấn đề đồng thời ở sampling, hình học hiển thị và temporal tracking.
- **Hướng sửa:** giữ aspect ratio ở capture; tính content rect của video trong stage để map bbox; track theo class/IoU/Kalman hoặc EMA tọa độ và giữ track ngắn khi frame miss; vẽ overlay bằng `requestAnimationFrame`/CSS transform không resize canvas mỗi response. Cân nhắc giảm inference nặng hoặc tách detector nhanh và OCR theo trigger.

### P1 — Một số mode kiểm thử gọi endpoint khác, nên kết quả khác auto brain

- **Vị trí:** `web_caregiver/app.js` L569–580; `code/api/server.py` các endpoint `/api/v1/vision/*` và `/api/v1/brain/process_frame`.
- **Ngắn:** mode auto gọi Context Brain; thuốc/tiền/vật cản chọn endpoint trực tiếp. Endpoint thuốc gọi checker trực tiếp, tiền gọi recognizer full frame, còn auto dùng gatekeeper/ROI. Chúng không phải cùng một inference path.
- **Tác động:** so sánh kết quả giữa mode dễ gây hiểu nhầm; bug một nhánh không được phản ánh ở nhánh khác. WebSocket camera cũng gọi brain trên mọi frame, trong khi dashboard HTTP auto chụp mỗi 1.2 giây.
- **Hướng sửa:** định nghĩa một service inference dùng chung; endpoint mode chỉ truyền task vào service. Hiển thị rõ `requested_mode`, `selected_mode`, `model/backend`, `fallback_reason` trong response.

### P1 — Lỗi model/OCR bị nuốt, telemetry và confidence thiếu trung thực

- **Vị trí:** `code/context_brain/coordinator.py` L261–265, L290–312, L326–348; `code/medicine_ocr/ocr_engine.py` L250–269; `code/vnd_currency/currency_recognizer.py` nhiều `except Exception`.
- **Ngắn:** exception detector thành `raw_objects=[]`, OCR lỗi thành danh sách rỗng, lỗi tiền bị `pass`. UI nhận “không thấy” thay cho lỗi cụ thể.
- **Dài:** Context Brain comment hứa gatekeeper 5–15ms; telemetry `fps` đếm request và cập nhật theo giây, không phải FPS camera/display; `cpu_contention_guarded=True` dù lock chỉ bao quanh brain và endpoint khác có thể gọi chung model. Confidence OCR là trung bình scores các dòng toàn ảnh, không phải confidence tên/HSD. `backend_used` có thể báo VietOCR dù không gọi VietOCR.
- **Tác động:** khó tìm bug, dashboard tạo kỳ vọng realtime/performance không đúng, threshold safety khó hiệu chỉnh.
- **Hướng sửa:** log exception có rate limit và mã lỗi; trả `model_unavailable`/`ocr_failed`; đo stage thực; phân biệt capture FPS, inference FPS và display FPS; confidence theo field; telemetry contention dựa trên đo thật.

### P2 — Overlay thuốc/tiền là khung giả định, không phải định vị đối tượng

- **Vị trí:** `code/context_brain/coordinator.py` L326–340 và L350–370.
- **Ngắn:** thuốc dùng hộp cố định `(x=.2,y=.2,w=.6,h=.6)`; tiền forced mode dùng khung cố định `(x=.15,y=.25,w=.7,h=.5)`.
- **Tác động:** dù nhận đúng tên/mệnh giá, khung không khoanh vùng vật thể thực; trong live view trông như camera nhận diện sai hoặc bbox giật/lệch.
- **Hướng sửa:** có detector/segmenter tạo ROI; nếu không có bbox thì đừng vẽ khung hoặc ghi rõ đó là vùng quét.

### P2 — Tài liệu và benchmark đang trộn prototype, synthetic và dữ liệu thật

- **Vị trí:** README.md bảng L20–26; `train_data/README.md` phần dữ liệu raw; `docs/03_du_lieu_va_nguon_train_data.md` L22–33; `docs/chat_logs/2026-11-23_dong_bo_tai_lieu_va_kien_truc_loi.md` và `docs/CHANGELOG_CODE.md` mục 23/11 22:58.
- **Ngắn:** README còn mô tả tiền 6 mệnh giá; changelog mới nói 9 mệnh giá. README cũng có cụm “đã hoàn thiện & kiểm thử” dù phần mở đầu cảnh báo prototype; bảng gợi ý phạm vi kiểm chứng rộng hơn bằng chứng trong repo. `train_data/README.md` mô tả 420 ảnh thuốc thật và 1.922 ảnh tiền thật; thư mục raw bị gitignore và workspace hiện chỉ có README/scripts, nên số ảnh/provenance không kiểm tra được từ checkout này.
- **Dài:** changelog nói 7.324 ảnh thật nhưng không thấy manifest/hash và dataset trong checkout. Bộ sinh thuốc `train_medicine_classifier.py` có renderer tổng hợp (_render_medicine_sample L475 trở đi) và random stratified split theo file ở L555–575/603–606; các biến thể cùng template có thể xuất hiện ở cả train/val/test. Cần kiểm tra split theo base image/product/session để tránh leakage trước khi tin F1.
- **Hướng sửa:** báo cáo riêng synthetic vs real, số ảnh theo class, nguồn/license, hash, split group và ngày tạo checkpoint. Đổi bảng README sang “prototype/đã có code/chưa xác nhận trên dữ liệu thực” cho từng module; đồng bộ danh sách mệnh giá. Không gọi F1 mô phỏng là chất lượng model ngoài đời.

### P0 — Depth fallback trả khoảng cách giả nhưng caller coi như đo thật

- **Vị trí:** `code/map_vision/depth_estimator.py` L118–171, L190–204; `code/api/server.py` L499–524; `code/context_brain/coordinator.py` L379–410.
- **Ngắn:** nếu model không load được, `predict_depth_map()` trả ma trận toàn `2.0` (L203–204), cùng định dạng với dự đoán thật và không gắn cờ fallback. Endpoint obstacle vẫn tính bbox distance từ ma trận đó.
- **Dài:** khi `frame_bgr`/RGB invalid cũng trả depth 2m (L195–200). `depth_estimator` mặc định trong pipeline không preload, local_files_only=True; nếu cache Transformers thiếu, model không tải và lần load sau bị chặn bởi `_load_attempted` (L118–139). `server.py` chỉ bắt exception, không kiểm tra `_load_error` hay model status. Từ đó người gọi nhận khoảng cách 2m và cảnh báo SAFE/WARNING như phép đo đã chạy. Trong brain, min-distance toàn ảnh từ map fallback cũng là 2m.
- **Tác động:** đo sai âm thầm nguy hiểm hơn việc báo lỗi; model chưa có file local trong `models/` (workspace chỉ thấy EfficientDet/YOLO, không thấy Depth Anything) nên tình huống này cần được xác minh đặc biệt.
- **Hướng sửa:** depth API trả `(depth_map, source/status)` hoặc lỗi rõ; không dùng hằng 2m làm giả output production. Nếu không có depth thật thì báo UNKNOWN, không dùng giá trị đó để kết luận lối đi an toàn. Expose model id/load error/latency trong telemetry.

### P0 — Haptic và voice dùng khoảng cách/ngưỡng không nhất quán

- **Vị trí:** `code/map_vision/depth_estimator.py` L353–370; `code/context_brain/coordinator.py` L389–410, L445–470; `code/api/server.py` L517–535, L853–855; `code/map_vision/haptic_alert.py` L174–258.
- **Ngắn:** `estimate_object_distance_m()` mặc định làm tròn tới 0.5m; haptic nhận `raw_distance_m` nếu có, nếu không lấy `distance_m`. Các nhánh và endpoint không giữ cùng một raw/rounded contract.
- **Dài:** brain tính `min_dist` từ phân vị 5 của gần như toàn ROI depth, nhưng endpoint obstacles cũng ưu tiên min depth này cho fallback haptic; nó có thể thuộc pixel không phải vật cản/không thuộc detection. Trong WebSocket nếu objects rỗng, code dựng objects giả từ overlay thuốc/tiền (L841–851) rồi feed vào `evaluate_obstacles`; khoảng cách mặc định 1.5m có thể phát WARNING giả. Ngược lại khi distance invalid, `evaluate_obstacles` là UNKNOWN rồi fallback `evaluate(min_dist)` có thể cảnh báo không có label/hướng.
- **Tác động:** UI/TTS có thể nói khoảng cách khác với mức rung, hoặc kích hoạt haptic từ vùng nền/khung giả, đặc biệt trong mode thuốc/tiền.
- **Hướng sửa:** chỉ dùng detection obstacle đã xác thực cho haptic; dùng distance raw cho ngưỡng và làm tròn riêng lúc đọc; loại bỏ synthesize obstacle từ overlay task khác; min-distance chỉ tính trong bbox/ROI hành lang có logic occupancy rõ.

### P1 — Định vị localizer dùng score detector sai đơn vị và default hướng 0°

- **Vị trí:** `code/map_vision/localizer.py` L216–285, L314–408; `code/map_vision/drift_detector.py` L601–680.
- **Ngắn:** localizer lấy `confidence` hoặc `score` làm trọng số (L245–246), nhưng detector trả `score` 0..1 trong L_build_detection_item; đây là độ tin cậy phân loại, không phải uncertainty của khoảng cách. Nếu thiếu angle, fallback gán 0° (L275–277).
- **Dài:** quan sát YOLO có `angle_deg` xấp xỉ theo vị trí ngang và FOV mặc định 60°; không có heading/pose camera trong API. Với 1 mốc, output vẫn là một tọa độ duy nhất `confidence=low`; với 2 mốc vòng giao có thể có nghiệm đối xứng và dựa vào prior/angle để phân giải. Trong brain/API không có prior vị trí liên tục hoặc heading ổn định truyền vào. Nhiều object cùng label được dedupe giữ object có detector score cao nhất (L258–262), dù object đó không nhất thiết là landmark gần/đúng.
- **Tác động:** dashboard có thể trình bày một điểm (x,y) chính xác bề ngoài nhưng confidence thấp hoặc nghiệm chọn sai phía; vị trí thay đổi theo hướng camera và thứ tự detection.
- **Hướng sửa:** bắt buộc heading/camera calibration cho localization; không dùng detector score làm range weight; chỉ công bố vị trí khi confidence và geometry đạt điều kiện, nếu không trả vùng/unknown. Tận dụng prior/odometry và giữ cùng track landmark qua frame.

### P1 — Map drift gần như không chạy trên luồng camera chính

- **Vị trí:** `code/context_brain/coordinator.py` L99–116, L397–410; `code/api/server.py` L857–865; `code/map_vision/drift_detector.py` L756–839.
- **Ngắn:** hàm `check_drift` cần `user_position` để suy ra tọa độ thế giới từ label + distance + angle (drift_detector.py L756–785). Nhưng `/ws/camera` gọi `check_drift(detected_objects=objects)` không truyền `user_position` (server.py L863), nên `_resolve_world_position` trả None cho detections thông thường và không phát hiện drift.
- **Dài:** Context Brain cũng chỉ tạo `pre_objects`, depth/distance và overlay, không gọi `check_drift` ở frame path. `handle_voice_navigation()` gọi drift detector nhưng nhận observations từ lời gọi, không có camera frame tự động. Trường hợp duy nhất drift được tính là observation có `offset_m` hoặc world position sẵn có, điều không được tạo bởi detector thường.
- **Tác động:** sơ đồ/tài liệu thể hiện drift alert tích hợp camera, nhưng auto continuous path không đủ dữ liệu để thực thi. Hệ thống thường trả “khớp với bản đồ gốc” dù chưa so sánh tọa độ thế giới.
- **Hướng sửa:** ghép output localizer + camera heading + distance vào tọa độ world rồi truyền user position; nếu thiếu pose thì trả `NOT_EVALUATED`, không trả thông điệp “khớp”.

### P1 — Tác vụ AI đồng bộ chặn event loop FastAPI và có thể nghẽn dashboard

- **Vị trí:** `code/api/server.py` L480–535, L579–606, L630–660, L782–900.
- **Ngắn:** endpoint là `async def` nhưng gọi thẳng YOLO, Depth Anything, PaddleOCR, PyTorch inference và `process_continuous_frame` đồng bộ trong cùng event loop.
- **Dài:** `/ws/camera` xử lý từng frame theo thứ tự; việc inference nặng chặn coroutine, dashboard update, camera upload và websocket sensors trên worker đó. HTTP nhiều client cũng có thể tranh model toàn cục. `ContextAwareCoordinator._lock` chỉ tuần tự hóa lời gọi brain, không bao trùm endpoint obstacles/medicine/currency độc lập. Không thấy giới hạn kích thước bytes/độ phân giải trước decode hoặc queue/backpressure trong camera WS.
- **Tác động:** camera, HUD và caregiver dashboard giật/đơ theo OCR/depth; tăng số client có thể làm latency phình và memory tăng.
- **Hướng sửa:** chuyển inference sang worker thread/process có semaphore theo model; giới hạn byte/megapixel, drop frame cũ khi queue đầy, timeout/cancellation; dùng một inference scheduler và đo queue wait riêng inference time.

### P1 — Cache camera không bounded, cache hit gây side effect không đồng nhất

- **Vị trí:** `code/api/server.py` L380–381, L443–475, L594–605, L895–910; `code/medicine_ocr/medicine_checker.py` phần `_eval_cache` và `evaluate_medicine` L342 trở đi.
- **Ngắn:** hai dict cache global tăng không giới hạn theo hash ảnh; camera stream tạo frame liên tục nên phần lớn frame mới sẽ tích lũy mãi.
- **Dài:** medicine endpoint cache hit vẫn append log, route alert, broadcast và save snapshot (L446–475), nhưng brain path có cache nội bộ ở medicine checker và nhánh `/api/v1/brain/process_frame` append log/broadcast nhưng không gọi cùng alert routing. Cache key chỉ hash bytes ở API, trong checker hash resized pixel; policy/language/profile/date không là một phần key. Nếu profile hoặc ngày kiểm tra đổi, kết quả cached có thể giữ trạng thái cũ đến process restart. Kết quả cached cũng lưu latency từ lần đầu.
- **Tác động:** memory leak trong phiên dài, cảnh báo/log lặp theo ảnh tĩnh, luồng mode khác có side effects khác nhau, và kết quả medicine có thể stale.
- **Hướng sửa:** LRU/TTL giới hạn số entry và byte; cache chỉ inference thuần, side effect thực hiện một lần qua event id; thêm profile version/current date/model version vào key hoặc không cache kết luận safety; bỏ latency khỏi payload cache.

### P2 — Response `/ws/camera` gán nhãn obstacle cho mọi brain state

- **Vị trí:** `code/api/server.py` L837–865, L867–878.
- **Ngắn:** kể cả MEDICINE_SCAN/CURRENCY_SCAN, code vẫn đánh giá haptic, localizer và drift trên `objects`; khi objects rỗng lại chuyển overlay bbox thành object giả ở L841–851.
- **Tác động:** nhãn “100.000 đ” hoặc tên thuốc bị dùng như landmark/obstacle; gọi drift và haptic trên dữ liệu không có khoảng cách hợp lệ. Đây vừa tạo cảnh báo sai, vừa tốn CPU và gây telemetry khó hiểu.
- **Hướng sửa:** branch theo `brain_state`; chỉ chạy depth/haptic/localizer/drift cho NAV_OBSTACLES. Schema output tách `task_result` khỏi `obstacle_objects`; không ép overlay bbox sang object data.

## Kế hoạch sửa đề xuất cho AI tiếp theo

1. Thêm instrumentation trả đúng error/model/backend và xác minh metadata các checkpoint so với code train.
2. Sửa capture giữ tỷ lệ, map overlay theo content rect, sau đó thêm tracking/làm mượt bbox và kết quả theo thời gian.
3. Tách inference service theo task; thay edge gatekeeper và fixed ROI bằng định tuyến/detector có kiểm chứng.
4. Làm rõ pipeline thuốc: OCR thực sự, crop từng trường, classifier chỉ dùng cho vai trò đã train; không nhầm nhãn bao bì thành tên thuốc.
5. Xác minh dataset/checkpoint theo manifest và split group; lập benchmark ảnh camera thực gồm blur, xa/gần, góc xoay, mặt trước/sau, vật ngoài phân phối.
6. Đồng bộ README, train data docs, changelog và sơ đồ chỉ sau khi behavior được xác minh.

## Giới hạn rà soát

Đây là phân tích tĩnh trên code và file có trong checkout. Chưa chạy benchmark, chưa tái hiện trên camera thật, và không thể xác minh dữ liệu raw/checkpoint provenance vì dataset bị loại khỏi workspace/Git theo `.gitignore`. Các lỗi về chất lượng ảnh và nhận diện cần được xác nhận bằng bộ ảnh gốc cùng log inference, không chỉ bằng metric train.
