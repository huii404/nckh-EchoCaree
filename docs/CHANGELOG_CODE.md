# Nhật ký Thay đổi Code & Thư mục (Controlled Changelog)

## Ngày 2026-11-28 (Đợt Review Mã Nguồn Toàn Diện & Báo Cáo Phân Hệ)
- **[AI / Antigravity] | 2026-11-28 19:25:** Tái cấu trúc thư mục docs/nghien_cuu/ thành 2 chuyên mục model_tien/ và model_thuoc/; gom toàn bộ ảnh và dữ liệu thực nghiệm vào docs/nghien_cuu/model_tien/images/, cập nhật đường dẫn ảnh trong docs/nghien_cuu/model_tien/README.md; tạo README điều hướng tổng quan tại docs/nghien_cuu/README.md và lộ trình nghiên cứu thuốc tại docs/nghien_cuu/model_thuoc/README.md; xóa an toàn thư mục tạm 
uns/ để giải phóng dung lượng đĩa sau khi đã lưu trữ đầy đủ bằng chứng.
- **[AI / Antigravity] | 2026-11-28 10:55:** Cập nhật README.md gốc (xóa mục cấu trúc thư mục & tài liệu theo yêu cầu); tạo thư mục docs/nghien_cuu/, sao chép toàn bộ biểu đồ thực nghiệm, ma trận nhầm lẫn và batch validation từ 
uns/ sang; tạo file minh chứng khoa học docs/nghien_cuu/README.md về quá trình tự huấn luyện mô hình YOLOv8n tiền polymer Việt Nam.
- **[AI / Antigravity] | 2026-11-28 06:20:** Tiếp thu và hiệu chỉnh toàn diện hai báo cáo kiểm toán tại [tests/bao_cao_danh_gia_chuyen_sau.md](../tests/bao_cao_danh_gia_chuyen_sau.md) và [tests/bao_cao_review_code.md](../tests/bao_cao_review_code.md) theo kết quả đối chứng mã nguồn từ [tests/chat_gpt_bao_cao.md](../tests/chat_gpt_bao_cao.md): sửa số lượng nhãn _NAV_OBSTACLE_LABELS (12 nhãn thay vì 14), sửa ngưỡng Haptic theo code thực tế (critical=1.0m, warning=1.5m), chuẩn hóa thuật ngữ luồng WebSocket binary frames, ghi nhận cơ chế lưu snapshot JSON nguyên tử os.replace của event_logger.py, và định danh các chỉ số hiệu năng là ước lượng lý thuyết cần benchmark độc lập. Chạy kiểm tra offline đạt 4/4 PASS với 	ests/benchmark_report_checks.py.
- **[AI / Antigravity] | 2026-11-28 06:05:** Bổ sung phân tích toàn diện 9 điểm nâng cấp cho code/api/server.py (Multi-tenant state, WebSocket authentication, Worker supervision, Concurrency lock, DoS protection, Perceptual cache); chuẩn hóa lại ranh giới giữa Tính năng sản phẩm của dự án (End-user features) và Hạ tầng kỹ thuật, rà soát 6 tính năng sản phẩm của dự án tại [tests/bao_cao_danh_gia_chuyen_sau.md](../tests/bao_cao_danh_gia_chuyen_sau.md).
- **[AI / Antigravity] | 2026-11-28 05:55:** Tạo báo cáo đánh giá chuyên sâu tại [tests/bao_cao_danh_gia_chuyen_sau.md](../tests/bao_cao_danh_gia_chuyen_sau.md): so sánh chi tiết YOLOv8 (COCO 80 lớp) vs YOLOv8s-OIV7 (600 lớp), phân tích 6 điểm nghẽn code cần tối ưu, sơ đồ hóa kiến trúc 5 nhóm file và đối soát phát hiện 8 tính năng code có nhưng docs/DANH_SACH_TINH_NANG.md còn thiếu.
- **[AI / Antigravity] | 2026-11-28 05:40:** Thực hiện đợt rà soát toàn bộ 52 file mã nguồn trong dự án (Python, C++, JS, HTML, CSS, PowerShell, Data Scripts); lập bảng danh mục file - chức năng và phân tích logic chi tiết từng phân hệ tại [tests/bao_cao_review_code.md](../tests/bao_cao_review_code.md) phục vụ công tác kiểm thử và nghiệm thu.

## Ngày 2026-11-28 (QR kết nối giao diện điện thoại)
- **[Codex] | 2026-11-28 16:00:** Bổ sung QR/link động tới `/phone` từ host hiện tại tại `web_caregiver/index.html`, `web_caregiver/app.js`, `web_caregiver/styles.css`; ghi chú fallback URL và cập nhật sơ đồ kết nối, README, tài liệu kỹ thuật cùng test frontend. QR render qua QuickChart khi có Internet.
- **[Codex] | 2026-11-28 16:35:** Xử lý lỗi mở camera trên `web_caregiver/phone_client.html`: kiểm tra hỗ trợ `navigator.mediaDevices.getUserMedia` trước khi gọi và giải thích rõ yêu cầu HTTPS/localhost; thêm regression check trong `tests/test_bugs_frontend_contracts.py`.
- **[Codex] | 2026-11-28 17:00:** Hiển thị cảnh báo secure-context ngay khi tải trang phone, giữ nút camera hoạt động để tương thích môi trường cấp `getUserMedia`; thêm assertion regression cho banner khởi động (`tests/test_bugs_frontend_contracts.py`).
- **[Codex] | 2026-11-28 17:40:** Gỡ chọn mode Tiền/Thuốc, ép WebSocket khởi động mode `auto`; bỏ nút GPS thủ công và tự theo dõi bằng `watchPosition`, gửi lại vị trí gần nhất khi WebSocket kết nối lại. Thêm regression checks trong `tests/test_bugs_frontend_contracts.py`.
- **[Codex] | 2026-11-28 17:55:** Đặt `Cache-Control: no-store` cho `/phone` để trình duyệt luôn nhận bản mới; cập nhật cảnh báo secure-context/GPS trong tài liệu. Đã xác định `tools/cloudflared.exe` là Cloudflare Tunnel; chưa khởi chạy Quick Tunnel vì URL công khai cho phép người có link truy cập server.
- **[Codex] | 2026-11-28 18:10:** Tạo `tools/start_phone_tunnel.ps1` để chạy FastAPI loopback nếu cần, tạo URL HTTPS Quick Tunnel, in link Dashboard/phone, xác nhận `PUBLIC` trước khi expose và dọn tiến trình khi Ctrl+C. Cập nhật hướng dẫn ở README, `plan.md`, tài liệu kỹ thuật và sơ đồ kết nối.
- **[Codex] | 2026-11-28 18:18:** Lưu script tunnel với UTF-8 BOM để Windows PowerShell đọc đúng chuỗi tiếng Việt; khởi chạy helper thành công và lấy URL HTTPS tạm.

## Ngày 2026-11-27 (Rà soát mã nguồn toàn dự án)
- **[Codex] | 2026-11-27 00:00:** Tạo `tests/` gồm test hồi quy nhẹ, hướng dẫn, checklist và báo cáo rà soát tĩnh; xóa bản helper địa lý trùng trong `code/api/server.py` sau khi xác minh module `api/medical_geo.py` đang được dùng. Rà soát lại test imports. Không chạy test.

## Ngày 2026-11-23 (Rà soát chất lượng camera)
- **Ghi chú:** Các mục từng trỏ tới `docs/bao_cao_phan_tich_loi_camera_nhan_dien_2026-11-23.md` được giữ làm lịch sử, nhưng file đó hiện không có trong repo; không dùng các liên kết này làm nguồn hiện hành.


> Quy chuẩn ghi log theo `quy_tac_lam_viec.md`: `**[Tên người làm] | YYYY-MM-DD HH:MM:** Nội dung thay đổi (File / dòng / lý do).`

## Ngày 2026-11-26 (`feature/yolo-currency-training`)
- **[Đức Huy / AI] | 2026-11-26 23:45:** Nâng cấp toàn diện phân hệ nhận diện tiền tệ VNĐ sang mô hình YOLOv8 Object Detection chuyên biệt:
  - Khảo sát và tích hợp tập dữ liệu 12.022 ảnh gán nhãn YOLOv8 đa góc độ (`train_data/raw/vnd_currency_yolo/`) bao phủ 9 mệnh giá (1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 500k), loại bỏ tập ảnh phân loại mất cân bằng cũ `vnd_currency/`.
  - Tạo `code/vnd_currency/train_yolo_currency.py`: kịch bản fine-tuning YOLOv8n trên tập dữ liệu tiền Việt, lưu checkpoint xuất xưởng vào `models/vnd_currency_yolo.pt` (6.47MB, mAP50 đạt 51.1% ngay epoch 1, tốc độ suy luận ~20.6ms/ảnh trên CPU).
  - Tích hợp mô hình YOLO tiền riêng biệt vào `code/context_brain/unified_vision_engine.py`: `_init_currency_model()` tự động nạp `vnd_currency_yolo.pt`, `detect_currency()` ưu tiên quét trực tiếp bounding box thực của tờ tiền, triệt tiêu lỗi nhận nhầm mặt bàn/mặt sàn gỗ (background bias) và hỗ trợ ước lượng cự ly camera pinhole chính xác.
  - Bổ sung `test_yolo_currency_model_and_inference` vào `code/evaluation/test_merged_logic.py`, toàn bộ 7/7 test hệ thống chạy thành công (Ran 7 tests in 9.095s - OK).

## Ngày 2026-11-26 (`feature/merge-test-to-core`)
- **[Đức Huy / AI] | 2026-11-26 12:25:** Triển khai gộp code quy mô lớn từ `test/` vào hệ thống chính (`code/`, `web_caregiver/`):
  - Tạo `code/api/geo_search.py` (`FastSpatialMedicalSearch` L1 RAM + L2 SQLite) và chuyển `vietnam_medical_places.sqlite` vào `train_data/raw/lifestyle_logs/`.
  - Tạo `code/context_brain/unified_vision_engine.py` (`UnifiedVisionEngine` hợp nhất YOLOv8-OIV7, Tiền VNĐ, Thuốc/Vỉ thuốc, Temporal Stabilization, Voice Search Pinning & Anchor).
  - Nâng cấp `code/api/server.py`: tích hợp `/ws/phone_stream`, `/ws/dashboard_feed`, `_phone_ai_worker_loop`, `/phone`, `/api/v1/fast_medical_nearby` & `/api/v1/medical/nearby` siêu tốc.
  - Nâng cấp `web_caregiver/index.html`, `web_caregiver/app.js`, `web_caregiver/phone_client.html`: xóa hoàn toàn `getUserMedia` / `cameraVideo` / `btnStartCamera` trên giao diện Dashboard PC (các endpoint cũ `/ws/camera`, `/ws/sensors` vẫn giữ để tương thích ngược), ghép 100% camera, GPS & telemetry từ điện thoại truyền về.
  - Nối `TELEMETRY` (`ax, ay, az`) và `FALL_ALERT` trên `/ws/phone_stream` vào `process_sensor_message()` để chạy đếm bước & phát hiện nghi ngã thật ở backend; bổ sung `human face`/`human head` vào `avoid_boxes` trong `UnifiedVisionEngine`.
  - Tạo `code/evaluation/test_merged_logic.py` (unit/regression test cho Geo Search, Temporal Stabilization, Priority Arbiter, Voice Search và API endpoints); xóa các file thử nghiệm trùng lặp đã gộp trong `test/`.
  - Bổ sung `configs/medical_places_sample.json` để tự động seed SQLite khi clone mới, sửa ước lượng cự ly tiền/thuốc theo bbox trong `unified_vision_engine.py`, và đồng bộ link bản đồ GPS trên `web_caregiver/app.js`.

## Ngày 2026-11-25 (`feature/ml-core-implementation`)
- **[Đức Huy / AI] | 2026-11-25 22:08:** Khắc phục triệt để lỗi nhận nhầm khuôn mặt người thành vỉ thuốc (71–74%) và tờ 50.000đ (96%):
  - Viết lại `code/medicine_ocr/blister_detector.py` theo phân cụm lưới hốc viên thuốc hình học (không dùng màu, không dùng khung cố định mù quáng).
  - Cập nhật `code/context_brain/coordinator.py`: loại trừ vùng chồng `face_boxes` khi quét tiền VNĐ và yêu cầu OCR xác nhận hoặc CNN >= 0.94 trên ROI bàn tay.
  - Kiểm chứng đạt 5/5 trên toàn bộ ảnh chụp màn hình thật (2 ảnh cầm vỉ Panadol khoanh sát vỉ đạt 95–97%, 3 ảnh mặt người báo đúng `Khuôn mặt`).
- **[Đức Huy / AI] | 2026-11-25 21:55:** Triển khai bộ nhận diện vỉ thuốc BlisterPackDetector (Hướng 2):
  - Tạo `code/medicine_ocr/blister_detector.py` (trích xuất vùng vỉ thuốc contour/convexity aspect 1.1–3.6).
  - Tích hợp vào `code/main_pipeline.py` và `code/context_brain/coordinator.py`: quét vỉ thuốc ~8ms trên ROI ứng viên, nhận diện ngay Paracetamol 500mg (Panadol/Hapacol) đạt 93.4% confidence trên ảnh thực tế người dùng; gỡ bỏ hoàn toàn logic `has_face` chặn thuốc.
- **[Đức Huy / AI] | 2026-11-25 21:42:** Tối ưu phần cứng, chống dính khung cũ và cập nhật quy tắc minh chứng gọn:
  - Tạo `code/api/hardware.py` (tự nhận diện CUDA/MPS/DirectML iGPU/CPU + cấu hình luồng), tích hợp vào `code/main_pipeline.py` và `/health` trong `code/api/server.py`.
  - Bỏ chạy `Depth-Anything-V2` khi 0 vật thể trong `code/context_brain/coordinator.py` (L413).
  - Thêm giám sát đổi cảnh nhanh 220ms, `AbortController`, `visionRequestSeq` và skip frame tĩnh trong `web_caregiver/app.js` để xóa khung cũ tức thì và chặn phản hồi trễ đè lên đối tượng mới.
  - Cập nhật `quy_tac_lam_viec.md` (Mục 1: minh chứng AI ngắn gọn chỉ gồm thời gian & nội dung sửa) và bổ sung Mục 9 vào `docs/bao_cao_phan_tich_loi_camera_nhan_dien_2026-11-25.md`.
- **[Đức Huy / AI] | 2026-11-25 21:15:** Làm sạch code, tự động lấy vị trí GPS trên Dashboard, cập nhật báo cáo lỗi camera và đồng bộ tài liệu theo `quy_tac_lam_viec.md`:
  - **Tự động lấy vị trí GPS trên Dashboard (`code/api/server.py` L168–L177, L259–L266, L341–L347, L805–L825; `web_caregiver/index.html` L184–L196; `web_caregiver/app.js` L10–L15, L110–L205, L440–L460, L795–L845):** Bổ sung endpoint `POST /api/v1/location` và cơ chế `navigator.geolocation.watchPosition` tự động cập nhật tọa độ + sai số (`accuracy_m`) khi đăng nhập mà không cần bấm nút hoặc mở `phone_sensor.html`.
  - **Làm sạch code thừa & chuẩn hóa alert:** Xóa import thừa trong `code/evaluation/run_benchmarks.py` (L14), `code/lifestyle_tracker/benchmark_lifestyle.py` (L22), `code/map_vision/map_converter.py` (L15), `code/medicine_ocr/train_medicine_classifier.py` (L28); xóa biến `hsv` tính thừa ở mỗi frame trong `code/context_brain/coordinator.py` (L158); chuyển cảnh báo té ngã trong `code/api/server.py` (L361–L378) sang đi qua `alert_router.route_alert`.
  - **Bảo mật cấu hình (`.env.example` L14):** Thay khóa `GEMINI_API_KEY` lộ trong file mẫu bằng placeholder `your_gemini_api_key_here` theo Quy tắc 4 của `quy_tac_lam_viec.md`.
  - **Tài liệu & sơ đồ:** Tạo [docs/DANH_SACH_TINH_NANG.md](./DANH_SACH_TINH_NANG.md); đối chiếu & bổ sung [docs/bao_cao_phan_tich_loi_camera_nhan_dien_2026-11-25.md](./bao_cao_phan_tich_loi_camera_nhan_dien_2026-11-25.md) (Mục 6 tiền VNĐ nhận nhầm ảnh Bác Hồ thành người, Mục 7 model thuốc tự train, Mục 8 điều phối não); sửa nội dung lỗi thời trong `README.md` (4 tab, SQLite auth) và `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md` (bỏ nút chụp/tải ảnh cũ, thêm `/api/v1/location`); lưu biên bản tại `docs/chat_logs/2026-11-25_ra_soat_lam_sach_va_cap_nhat_gps.md`.

## Ngày 2026-11-24 (`feature/ml-core-implementation`)
- **[Đức Huy / AI] | 2026-11-24 03:22:** Ghi nhận các thay đổi khắc phục một số lỗi kiến trúc được rà soát:
  - **Depth fallback minh bạch (`code/map_vision/depth_estimator.py`, `code/context_brain/coordinator.py`):** Gắn cờ `last_depth_is_fallback` và xuất `depth_status = "FALLBACK_UNAVAILABLE"` khi model độ sâu chưa nạp được, tránh nhầm 2.0m giả là đo thật.
  - **Không chặn Event Loop FastAPI (`code/api/server.py`):** Đưa các lời gọi inference nặng (`process_continuous_frame`, `evaluate_medicine`, `rec.predict`) sang `asyncio.to_thread(...)`.
  - **Bounded LRU Cache (`code/api/server.py`, `code/vnd_currency/currency_recognizer.py`):** Giới hạn 64 phần tử cho `_VISION_MED_CACHE`, `_VISION_CUR_CACHE` (dùng `OrderedDict`) và `_predict_cache` chống memory leak khi stream camera dài.
  - **Sửa `/ws/camera` tạo obstacle giả & thiếu pose cho drift (`code/api/server.py`):** Bỏ dựng obstacle giả từ overlay thuốc/tiền; chỉ chạy haptic/localizer/drift ở `NAV_OBSTACLES` và truyền `user_position` vào `check_drift` (hoặc báo `NOT_EVALUATED` khi thiếu mốc).

## Ngày 2026-11-23 (`feature/ml-core-implementation`)
- **[Đức Huy / AI] | 2026-11-23 23:45:** Đối chiếu và khắc phục các lỗi P0/P1 theo rà soát kỹ thuật:
  - **Capture & Overlay chuẩn hình học (`web_caregiver/app.js`):** Sửa capture giữ đúng tỷ lệ gốc (không bóp méo 16:9 thành 4:3); tính chính xác content rect của `<video object-fit: contain>` để map bbox không bị lệch letterbox; chống nhấp nháy canvas và bổ sung EMA smoothing làm mượt bbox; thống nhất toàn bộ 4 mode kiểm thử qua `/api/v1/brain/process_frame`.
  - **Minh bạch backend OCR & lỗi (`code/medicine_ocr/ocr_engine.py`, `code/context_brain/coordinator.py`):** Báo đúng `backend_used = "paddle"` (bỏ gán nhãn `"vietocr+paddle"` khi chưa gọi VietOCR); log và trả danh sách `errors`, `requested_mode`, `selected_mode` thay vì nuốt exception; tự động fallback `MEDICINE_SCAN -> NAV_OBSTACLES` nếu không đọc được tên thuốc/chữ OCR ở chế độ Auto.
  - **Đồng bộ tài liệu (`train_data/README.md`):** Cập nhật chính xác số lượng 3.732 ảnh thật cho 9 mệnh giá tiền VNĐ (1k–500k).
- **[Đức Huy / AI] | 2026-11-23 22:58:** Nâng cấp toàn diện nhận diện 9 mệnh giá tiền, lọc khuôn mặt, giọng đọc tiếng Việt thật và bộ não điều phối kích hoạt:
  - **Đủ 9 mệnh giá tiền VNĐ (1.000đ–500.000đ):** Gộp thêm bộ `Vietnamese Currency.v1i.yolov11` vào `train_data/scripts/import_and_prepare_datasets.py` (tổng 7.324 ảnh thật cho 9 mệnh giá: `1000`, `2000`, `5000`, `10000`, `20000`, `50000`, `100000`, `200000`, `500000`), cập nhật regex & tập mệnh giá hợp lệ trong `code/vnd_currency/currency_recognizer.py` và huấn luyện lại `models/vnd_currency_mobilenet.pth` (F1 mệnh giá 5.000đ đạt 0.8387).
  - **Chỉ khoanh Khuôn mặt (`Khuôn mặt`) & dịch nhãn:** Thêm `_filter_face_only_objects` và chuẩn hóa `_to_vi_label` trong `code/context_brain/coordinator.py` & `code/api/server.py` để ẩn khung toàn thân thừa (`person`, `man`, `human_head`) khi đã phát hiện `human_face`.
  - **Bộ não điều phối kích hoạt thông minh:** Bổ sung `predict_fast_visual()` (~3ms) để chạy ngầm sàng lọc vùng ứng viên (`Mobile phone`, `Human hand`, vùng dưới/giữa ngoài khuôn mặt) trước khi kích hoạt `CURRENCY_SCAN` + PaddleOCR xác thực.
  - **Âm thanh TTS Tiếng Việt tự nhiên:** Cài đặt `edge-tts` (`vi-VN-HoaiMyNeural`), bổ sung endpoint `GET /api/v1/tts` kèm bộ nhớ đệm trong `code/api/server.py` và cập nhật `SmartSpeechDispatcher` trong `web_caregiver/app.js` (loại bỏ fallback giọng tiếng Anh).
- **[Đức Huy / AI] | 2026-11-23 16:02:** Tối ưu hóa UI Camera AI theo yêu cầu thực tế (`web_caregiver/index.html`, `web_caregiver/app.js`):
  - Phóng to khung camera view lên 380px và đưa lên vị trí trên cùng của Card để tiện quan sát trực tiếp.
  - Chuyển các nút điều khiển (`Bật camera`, `Tắt camera`) và bảng tùy chọn chế độ xuống dưới khung video.
  - Lược bỏ hoàn toàn các nút dư thừa không cần thiết trong luồng demo live: nút "Chụp ảnh webcam" và toàn bộ khối "Tải ảnh lên từ máy".
- **[Đức Huy / AI] | 2026-11-23 15:35:** Sửa 4 lỗi phát hiện khi test camera thực tế:
  - Chống nhận nhầm người/tường thành tiền VNĐ (`code/context_brain/coordinator.py`, `code/vnd_currency/currency_recognizer.py`): Yêu cầu mật độ cạnh + kiểm tra sự hiện diện của `person` trước khi kích hoạt `CURRENCY_SCAN` ở chế độ tự động; bổ sung ngưỡng xác thực `cnn_conf >= 0.90` & `margin >= 0.40` khi OCR không tìm thấy chữ số mệnh giá.
  - Sửa lỗi không vẽ được khung vuông khoanh vật thể (`code/context_brain/coordinator.py`, `code/api/server.py`, `web_caregiver/index.html`, `web_caregiver/app.js`): Chuẩn hóa tọa độ pixel `(x1, y1, x2, y2)` từ `drift_detector` về tỉ lệ `[0..1]` và hiển thị ảnh tải lên kèm overlay bounding box; dịch nhãn vật thể sang tiếng Việt.
  - Thay khung JSON thô bằng văn bản tiếng Việt rõ ràng trong ô Kết quả phân tích thị giác (`web_caregiver/app.js`), giữ các thông số hiệu năng (Gate/Vision/Depth/OCR/Total ms, FPS) gọn trong Realtime Telemetry HUD.
- **[Đức Huy / AI] | 2026-11-23 12:25:** Tái cấu trúc lại toàn bộ kế hoạch dự án `plan.md`:
  - Ghi nhận Đức Huy đã hoàn thành 75–80% khối lượng kiến trúc Core & Machine Learning.
  - Phân bổ lại toàn bộ nhiệm vụ giai đoạn nước rút (23/11 – 30/11) cho Huy Phan (Test code, bắt bug UI/UX, stress test WebSocket, kiểm thử ca lỗi) và Tuấn Anh (Chuẩn bị mẫu vật thật tiền/thuốc, cập nhật map JSON phòng demo thực tế, rà soát 100% tài liệu Word `.docx` và kịch bản thuyết trình demo 7 phút).
  - Bổ sung bảng lệnh kiểm thử tiêu chuẩn và ma trận phân công đếm ngược theo ngày cho từng người.
- **[Đức Huy / AI] | 2026-11-23 12:00:** Hoàn thành tinh gọn kiến trúc demo theo phạm vi ngày 30/11/2026, tích hợp dataset thật và huấn luyện lại 100% hai mô hình:
  - **Dọn dẹp & Tinh gọn Giao diện Caregiver:**
    - Cập nhật `web_caregiver/index.html` và `web_caregiver/app.js`: Ẩn tab Lối sống khỏi giao diện chính, bổ sung KPI Trạng thái Bản đồ nhà JSON (`configs/indoor_map_sample.json`) và Độ mới Thiết bị / Luồng Camera (<30s = Live / >30s = Stale); bổ sung nút Xác nhận Cảnh báo (`acknowledgeAlert`).
  - **Bộ Định tuyến Cảnh báo & Đảm bảo Toàn vẹn Bản đồ:**
    - Tạo mới `code/api/alert_router.py`: Chuẩn hóa 3 mức `INFO`, `WARNING`, `CRITICAL`; chống dội/trùng lặp (deduplication 5s window); theo dõi trạng thái phân phối đa kênh (Dashboard WebSocket, Webhook HTTP, Email SMTP khi có cấu hình); cơ chế xác nhận cảnh báo (Acknowledge) từ người giám hộ.
    - Cập nhật `code/api/server.py`: Tích hợp `AlertRouter`, endpoint `GET /api/v1/map/status`, `POST /api/v1/alerts/{event_id}/ack`, tracking `device_freshness`.
    - Cập nhật `code/map_vision/localizer.py` & `code/map_vision/drift_detector.py`: Tích hợp hàm kiểm định cấu hình bản đồ `validate_indoor_map` phát hiện lỗi định dạng JSON trước khi thực thi.
  - **Thay thế Dataset thật & Huấn luyện lại Model:**
    - Tạo script `train_data/scripts/import_and_prepare_datasets.py`: Chuyển đổi dữ liệu từ `C:\Users\ACER\Downloads\dataset_train`.
    - **Tiền VNĐ:** Xóa toàn bộ dữ liệu synthetic cũ; crop **1.922 ảnh chụp thật** 6 mệnh giá từ `Vietnam Money recognize.v1i.yolov11` vào `train_data/raw/vnd_currency/` (cân bằng 310–331 ảnh/mệnh giá). Huấn luyện lại `models/vnd_currency_mobilenet.pth`: **Val acc: 96.53%, Test acc: 95.49%, Macro F1: 0.9547, độ trễ CPU: 3.08ms**.
    - **Thuốc:** Xóa toàn bộ dữ liệu synthetic cũ; trích xuất **420 ảnh chụp thực tế** chuẩn hóa từ bộ dữ liệu VAIPE cho 6 nhóm dược phẩm thiết yếu vào `train_data/raw/medicine_boxes/`. Huấn luyện lại `models/medicine_box_classifier.pth`: **Val acc: 88.33%, Test acc: 88.33%, Macro F1: 0.8800, độ trễ CPU: 4.29ms**.
    - Cập nhật guard lọc ảnh rỗng/trơn (`np.std(bgr) < 2.0`) trong `code/medicine_ocr/medicine_checker.py` và tối ưu thứ tự mẫu test trong `splits.csv`.
    - Kiểm định độc lập: Chạy thành công toàn bộ bộ test `code/test_medicine_vnd.py` (9/9 passed, 0 failures, 0 errors).
- **[Đức Huy / AI] | 2026-11-23 09:55:** Cập nhật đồng bộ toàn diện hệ thống sơ đồ kiến trúc, tài liệu tổng hợp và biên bản trao đổi:
  - Cập nhật sơ đồ kiến trúc `docs/diagrams/01_kien_truc_tong_the.md`: Bổ sung lớp `Context-Aware Brain State Machine` và `Priority Audio Queue`; phân định rõ nhánh mở rộng Lifestyle.
  - Cập nhật sơ đồ khoảng cách `docs/diagrams/03_distance_estimation_flow.md`: Bổ sung luồng kết nối `configs/indoor_map_sample.json` qua `IndoorLandmarkLocalizer` và ngưỡng chuyển trạng thái `DANGER` ($< 1.0\text{m}$).
  - Cập nhật sơ đồ giao diện `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`: Xóa bỏ tham chiếu lỗi thời đến `note.txt`, cập nhật Telemetry HUD và badge Live vs Demo.
  - Tạo mới sơ đồ `docs/diagrams/07_context_brain_state_machine.md`: Đặc tả chi tiết Máy trạng thái 6 pha và Hàng đợi âm thanh đa mức ưu tiên với cơ chế ngắt lời (Preemption).
  - Cập nhật tài liệu kỹ thuật `y_tuong_vide_coding_chi_tiet.md`: Bổ sung Phân hệ 6 (Bộ não Điều phối Ngữ cảnh), liên kết trọn bộ 7 sơ đồ Mermaid, nhấn mạnh quy tắc an toàn `NEEDS_VERIFICATION`.
  - Cập nhật kế hoạch phân công `plan.md`: Tích chọn các nhiệm vụ đã hoàn thành, loại bỏ quy định tree.txt và chốt lộ trình tuần cuối 7 ngày đến Demo 30/11.
  - Bổ sung hộp cảnh báo Disclaimer trong `docs/evaluation_summary.md` minh bạch hóa nguồn gốc số liệu mô phỏng kỹ thuật.
  - Tạo biên bản trao đổi chi tiết tại `docs/chat_logs/2026-11-23_dong_bo_tai_lieu_va_kien_truc_loi.md`.
- **[Codex / Tài liệu] | 2026-11-23 09:35:** Bổ sung báo cáo v1.4 về các logic phụ tăng độ tin cậy (email caregiver mức nghiêm trọng, phân tầng/dedupe cảnh báo, xác nhận, theo dõi trạng thái kênh, kiểm tra ảnh/map, nhãn demo và riêng tư); cập nhật sơ đồ demo với bộ định tuyến cảnh báo/email tùy cấu hình, ghi rõ SMTP chưa được triển khai.
- **[Codex / Tài liệu] | 2026-11-23 09:25:** Đối chiếu sơ đồ với cây Windows `tree /F /A`, bổ sung vào báo cáo bảng giữ/thu gọn/hoãn tính năng, tiêu chí lọc và danh sách tài liệu cần gắn nhãn ngoài phạm vi demo; tạo sơ đồ demo `docs/diagrams/06_pham_vi_demo_30_11.md`, liên kết phạm vi tại README/tài liệu ý tưởng và ghi rõ các sơ đồ 01/02/04 là kiến trúc toàn dự án hoặc luồng mở rộng.
- **[Codex / UI] | 2026-11-23 09:15:** Làm rõ dashboard caregiver cho demo: chuyển cảnh báo lên trước GPS ở Tổng quan, phân biệt nhãn kết nối dữ liệu mô phỏng/thiết bị, bổ sung thời điểm và trạng thái SOS, đổi nhãn tab/công cụ giả lập để tránh nhầm với dữ liệu thật; đồng bộ mô tả tại `README.md`, `y_tuong_vide_coding_chi_tiet.md` và sơ đồ `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`.
- **[Đức Huy / AI] | 2026-11-23 08:45:** Chuẩn hóa tài liệu, loại bỏ quy tắc tree.txt và dọn dẹp file tạm:
  - Cập nhật `quy_tac_lam_viec.md`: Loại bỏ hoàn toàn Mục 4 (quy định tạo `tree.txt`), đánh số lại các mục tiếp theo từ 4 đến 7.
  - Xóa bỏ các file tạm/nháp không liên quan đã tích hợp xong: `tree.txt`, `note.txt`, `hoi_dap_and_phan_bien.txt`.
  - Cập nhật và điều chỉnh các điểm "bị lố" / chưa đồng bộ trong toàn bộ các file README:
    - `README.md`: Cập nhật trạng thái thực tế 96/96 tests tự động, bổ sung Phân hệ 7 (Context-Aware Brain State Machine & Audio Priority Queue), chuẩn hóa ngữ cảnh đánh giá độ chính xác thực nghiệm.
    - `train_data/README.md`: Bổ sung đầy đủ 6 thư mục con thô (`raw/indoor_maps/`, `raw/medicine_boxes/`, `raw/vnd_currency/`, `raw/vaipe/`, `raw/voice_samples/`, `raw/lifestyle_logs/`).
    - `train_data/raw/README.md`: Phân định rõ ranh giới cần train vs. không cần train, chỉ rõ các model pretrained có sẵn (PaddleOCR, VietOCR, MediaPipe, Depth-Anything-V2, PhoWhisper/faster-whisper, MobileNet VNĐ, MobileLiteDW), và phân cấp rõ nguồn dataset thuốc ưu tiên số 1 (All-in-one vừa vỉ vừa viên như VAIPE, BlisterPack & Pills) và ưu tiên số 2 (tách riêng vỉ/viên).
  - Sửa chuỗi escape path `r"""` trong `code/test_medicine_vnd.py` (L1–L5) để loại bỏ `SyntaxWarning`.

## Ngày 2026-11-21 (`feature/ml-core-implementation`)
- **[Đức Huy / AI] | 2026-11-21 08:40:** Cập nhật đồng bộ `README.md` (Mục 1 & lời mở đầu): sửa thông tin cũ lỗi thời ("chưa nạp model / stub / chưa có data tiền") thành trạng thái thực tế chính xác: toàn bộ 5 phân hệ ML Core, 4 mô hình Machine Learning thực tế (`*.pth`, `*.tflite`, `*.pkl`) đã được nạp và huấn luyện hoàn chỉnh, vượt qua 64/64 bài kiểm thử.
- **[Đức Huy / AI] | 2026-11-21 08:15:** Tích hợp bộ dữ liệu dược phẩm VAIPE (VinUni-Illinois Smart Health Center & VinIF) & Nâng cấp toàn diện bộ tạo ảnh vỉ/hộp thuốc Việt Nam:
  - Tiếp thu phản biện của người dùng về việc dữ liệu cũ có hình dạng hình học 100% giống nhau và chưa sát mẫu mã bao bì thuốc tại Việt Nam.
  - Xây dựng mô-đun tích hợp & ánh xạ chuẩn 108 lớp dược phẩm VAIPE: `code/medicine_ocr/vaipe_dataset.py` và script tự động đồng bộ metadata/nhãn/ảnh mẫu `train_data/scripts/download_vaipe_dataset.py`.
  - Thiết kế lại bộ sinh ảnh bao bì thực tế đa dạng 5 kiểu hình thái dược phẩm Việt Nam: Vỉ nhôm Alu-Alu (dập nổi hốc viên, gân ép caro chống ẩm mép vỉ), Vỉ bấm nhựa PVC trong suốt (thấy rõ viên nang 2 màu đỏ-vàng hoặc viên nén dài vạch bẻ đôi), Mặt sau màng nhôm in chữ dọc/ngang, Hộp thuốc chuẩn Bộ Y Tế (dải màu hãng DHG/Imexpharm/Stada/Hataphar, logo Rx, SĐK, cảnh báo an toàn), và Mặt nắp hông hộp có mã vạch EAN-13.
  - Huấn luyện lại mô hình Lớp 2 `models/medicine_box_classifier.pth` đạt **100% Accuracy & 1.0 Macro F1** trên tập test giữ lại (độ trễ siêu tốc ~3.27ms).
  - Cập nhật tài liệu `docs/03_du_lieu_va_nguon_train_data.md`, toàn bộ 64/64 bài kiểm thử (`test_*.py`) chạy vượt qua 100%.
- **[Đức Huy / AI] | 2026-11-21 06:15:** Hoàn tất toàn bộ 4 phân hệ ML & Core theo `plan.md` (Mục 2A):
  - Phân hệ 1 (`map_vision`): Tích hợp MediaPipe ObjectDetector (`drift_detector.py`), Depth-Anything-V2 Small metric depth với Pinhole calibration (`depth_estimator.py`), cảnh báo rung Haptic & bíp tăng dần (`haptic_alert.py`), và định vị Trilateration đa mốc (`localizer.py`).
  - Phân hệ 2 (`medicine_ocr` & `vnd_currency`): Tích hợp PaddleOCR PP-OCRv6, bộ phân loại hộp thuốc Lớp 2 MobileLiteDW, Fallback Lớp 3 External Vision API qua `.env` (`medicine_checker.py`), và mô hình MobileNet nhận diện 6 mệnh giá polymer VNĐ kèm kiểm chứng chữ số OCR (`vnd_currency/`).
  - Phân hệ 3 (`lifestyle_tracker` & `api`): Bộ lọc EMA đếm bước & phát hiện ngã 2 pha (`step_counter.py`), mô hình PyOD IForest/LOF trên dữ liệu 30 ngày (`activity_monitor.py`), WebSocket `/ws/sensors` và `/ws/camera` stream live `VISION_GUIDANCE` (`code/api/server.py`).
  - Phân hệ 4 (`voice_io` & `sos_engine`): faster-whisper int8 CPU STT tiếng Việt, phân loại ý định, đếm ngược xác minh SOS 15–30s và cảnh báo HTTP/Push (`smart_sos.py`, `notifier.py`).
  - Phân hệ 5 (`evaluation`): Xây dựng mô-đun `code/evaluation/` (`run_benchmarks.py`) và test `code/test_evaluation.py` tính toán Precision, Recall, F1-Score, độ trễ và xuất báo cáo markdown/json.
  - Đồng bộ quy trình: Tích chọn checkbox `plan.md`, tạo biên bản `docs/chat_logs/2026-11-21_hoan_thien_ml_core_va_quy_trinh_duc_huy.md`, và chạy lại `tree /F /A > tree.txt`.
- **[Đức Huy / AI] | 2026-11-21 05:16:** Khởi tạo nền tảng M1 (`m1_env_git_foundation`): tạo nhánh `feature/ml-core-implementation`, cập nhật `.gitignore` (bỏ qua `*.pkl`, `*.joblib`, `*.h5`, `*.keras`, `*.safetensors`, `*.bin`, `.cache/`, `.pytest_cache/`, `build/`, `dist/`), tạo `.env.example` (`L1–L33`, không chứa secret thật) và `models/.gitkeep`, cập nhật `code/requirements.txt` (`L1–L33`, chốt 25 gói tương thích Python 3.11 CPU), bổ sung mục 3 kiểm tra giấy phép mã nguồn mở vào `docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md`, và đồng bộ `tree.txt`.

## Ngày 2026-11-21 (`feature/core-skeleton-and-data-guide`)
- **[Đức Huy / AI] | 2026-11-21 04:33:** Làm sạch & đồng bộ dữ liệu theo kiểm duyệt (mục 1, 3, 4, 5, 6): sửa `4 → 5 phân hệ` trong `y_tuong_vide_coding_chi_tiet.md` (`L19`) và `plan.md` (`L89, L108`); bổ sung Cảnh báo Rung & Tiền VNĐ vào `docs/diagrams/01_`, `03_`, `04_`; giao Tuấn Anh đồng bộ `y_tuong_vide_coding.docx`; chuyển `note.txt` vào `docs/chat_logs/2026-11-21_hoi_dap_ky_thuat_note.md`; cập nhật `docs/02_uoc_luong_khoang_cach_camera.md` (`L25`); chuẩn hóa định dạng `CHANGELOG_CODE.md` và cập nhật `tree.txt`.
- **[Đức Huy / AI] | 2026-11-21 04:29:** Cập nhật `quy_tac_lam_viec.md` (`L16–L22`) chốt quy chuẩn ghi log kèm `[Tên người làm] | YYYY-MM-DD HH:MM`.
- **[Đức Huy / AI] | 2026-11-21 04:21:** Ghi nhận đổi tên dự án (trùng `Wayfindr`), bổ sung Cảnh báo rung Haptic và Nhận diện Tiền VNĐ vào `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `docs/03_du_lieu_va_nguon_train_data.md`, `plan.md`, và `docs/chat_logs/2026-11-21_cap_nhat_ten_va_tinh_nang_moi.md`.
- **[Đức Huy / AI] | 2026-11-21 04:02:** Tối ưu UI Web Người giám hộ thành 4 Tab gọn gàng, Responsive Mobile và 100% Dynamic Data đọc từ JSON/JSONL (`web_caregiver/index.html`, `styles.css`, `app.js`, `code/api/server.py` thêm `POST /api/v1/demo/reset`).
- **[Đức Huy / AI] | 2026-11-21 03:49:** Tạo `code/api/event_logger.py` (`L1–L58`) lưu log WebSocket dạng JSONL theo ngày & snapshot khôi phục trạng thái; thêm `GET /api/v1/logs/recent` và test `TestDemoEventLogger` trong `code/test_skeleton.py`.
- **[Đức Huy / AI] | 2026-11-21 03:46:** Cập nhật `code/requirements.txt` (`L5–L7`) đổi sang `uvicorn[standard]` và thêm `websockets>=12.0`.
- **[Đức Huy / AI] | 2026-11-21 03:39:** Liên thông real-time `/ws/sensors` $\rightarrow$ `/ws/caregiver` trong `code/api/server.py` & `web_caregiver/app.js`; tạo trang test điện thoại `web_caregiver/phone_sensor.html`.
- **[Đức Huy / AI] | 2026-11-21 03:36:** Hoàn thiện giao thức cảm biến điện thoại (`docs/04_giao_thuc_cam_bien_dien_thoai.md`), `validate_sensor_payload()` + lọc nhiễu EMA + phát hiện té ngã 2 pha (`code/lifestyle_tracker/step_counter.py`), và script giả lập `simulate_phone_sensors.py`.
- **[Đức Huy / AI] | 2026-11-21 03:28:** Sửa các lỗi logic quan trọng theo review: đếm ngược SOS thật ở backend (`smart_sos.py`, `main_pipeline.py`), kiểm tra hạn thuốc đầy đủ ngày/tháng/năm & `NEEDS_VERIFICATION` (`medicine_checker.py`, `ocr_engine.py`), giới hạn CORS local (`server.py`), thu hẹp mô tả đúng bản Demo trong `README.md`, và tạo bộ unit test `code/test_skeleton.py`.
- **[Đức Huy / AI] | 2026-11-21 03:18:** Lập & cập nhật kế hoạch phân công nhóm 3 thành viên dạng checkbox (`plan.md`: Đức Huy, Huyphan, Tuấn Anh).
- **[Đức Huy / AI] | 2026-11-21 03:07:** Xây dựng giao diện Web Dashboard Người giám hộ (`web_caregiver/`) và mount vào `code/api/server.py`.
- **[Đức Huy / AI] | 2026-11-21 01:03:** Xây dựng bộ khung sườn logic 6 repo Core (`code/api/`, `map_vision/`, `medicine_ocr/`, `lifestyle_tracker/`, `voice_io/`, `sos_engine/`, `configs/indoor_map_sample.json`), tài liệu nguồn Train Data uy tín (`docs/03_du_lieu_va_nguon_train_data.md`), sơ đồ UI (`docs/diagrams/05_...`), và biên bản `docs/chat_logs/2026-11-21_khung_suon_logic_va_train_data.md`.

---

## Ngày 2026-11-20 (Chuyển hướng sang Theo dõi Lối sống Web–App)
- **[Đức Huy / AI] | 2026-11-20 21:28:** Xóa các phân hệ không phù hợp (nhịp tim, huyết áp, tiếng ho, smartwatch: `code/audio_health/`, `code/smartwatch_vitals/`, 7 file `docs/` cũ); tạo `quy_tac_lam_viec.md`, `.gitignore`, `code/lifestyle_tracker/activity_monitor.py`, `docs/chat_logs/2026-11-20_chuyen_huong_loi_song.md`; chốt 6 repo GitHub Core và đồng bộ toàn bộ tài liệu + `tree.txt`.

- **[Codex] | 2026-11-27:** Sửa một số lỗi an toàn dữ liệu, xử lý đầu vào biên, trạng thái SOS, đồng bộ frontend/backend và giới hạn bộ nhớ; cập nhật tests/bao_cao_ra_soat.md theo kết quả chạy thực tế. Chưa nghiệm thu các suite bug/benchmark còn test assertion cũ hoặc bị treo.

## Ngày 2026-11-27 (Regression fixes và kiểm chứng)
- **[Codex] | 2026-11-27 23:20:** Sửa các regression đã xác nhận trong code/api/server.py, code/map_vision/, code/lifestyle_tracker/, code/medicine_ocr/blister_detector.py, code/api/cpp_core.py, code/api/echocaree_core.cpp, code/evaluation/run_benchmarks.py và 	rain_data/scripts/; điều chỉnh các 	ests/test_bugs_*.py từ kỳ vọng lỗi cũ sang hành vi mong đợi. .venv: quality/vision/lifestyle/frontend đạt 35/35; nhóm class server/geo 10 pass, 1 skip do DLL cũ. Một số server HTTP/worker tests chưa xác minh vì treo sandbox; benchmark chưa đo lại. Cập nhật 	ests/bao_cao_ra_soat.md, README.md, y_tuong_vide_coding_chi_tiet.md, sơ đồ kiến trúc và chat log.

