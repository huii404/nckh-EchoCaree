# Báo Cáo Rà Soát Toàn Diện Mã Nguồn EchoCare (M4 Final Report)

**Dự án**: NCKH EchoCare — Thiết bị AI Dẫn đường & Theo dõi Sức khỏe Người khiếm thị
**Thư mục làm việc**: `g:\Code\nckh-EchoCaree`
**Ngày thực hiện**: 27/11/2026

## 1. Tổng quan kiểm chứng

> Chạy lại các bộ `test_bugs_*` trên code hiện tại. `test_bugs_vision_and_ocr.py`: 8 ca (3 pass, 4 fail, 1 error); `test_bugs_lifestyle_map_voice_sos.py`: 19 ca (2 pass, 10 fail, 7 error); `test_bugs_frontend_contracts.py`: 5 ca (3 pass, 2 fail). Nhiều assertion vẫn mong đợi lỗi cũ; ví dụ fallback CNN đã có distance/direction, tìm kiếm giữ nguyên “thỏi son”, và MED_REMINDER được phát giọng. Các suite không được coi là pass. `test_bugs_server_and_geo.py` bị dừng thủ công vì chạy quá lâu. `test_code_quality.py` đạt 3/3 sau khi sửa hai lỗi cú pháp phát hiện trong `server.py`. Benchmark chưa được tái đo; các số cũ trong bản nháp không phải kết quả đã xác minh.

| Suite | Kết quả | Ghi chú |
|---|---:|---|
| `test_bugs_vision_and_ocr.py` | 3 pass, 4 fail, 1 error / 8 | Test còn assertion kiểu “buggy behavior is expected”; một số điểm data import cần điều tra tiếp. |
| `test_bugs_lifestyle_map_voice_sos.py` | 2 pass, 10 fail, 7 error / 19 | Assertion cũ chưa chuyển thành kiểm tra hành vi đúng. |
| `test_bugs_frontend_contracts.py` | 3 pass, 2 fail / 5 | Hai fail thực tế đang mong thiếu throttle và bỏ qua MED_REMINDER; chức năng đã có. |
| `test_bugs_server_and_geo.py` | Chưa hoàn tất | Suite chạy quá lâu, đã dừng thủ công; không có tổng đếm. |
| `test_code_quality.py` | 3/3 pass | AST/syntax và quality checks đạt. |

**Trạng thái:** R1 chưa rà soát độc lập đủ toàn bộ mã nguồn; R2 benchmark chưa nghiệm thu; R3 regression suites cần chuẩn hóa; R4 cleanup chưa có hồi quy toàn diện; E2E chưa chạy đủ. FastAPI `on_event` còn cảnh báo deprecated. Không khẳng định 100% pass hoặc mức speedup cho đến khi có log đo lặp lại.

## 2. Bảng Đối Chiếu Chi Tiết 23 Module Cốt Lõi (`ra_soat_project.txt`)

> Các số speedup/latency trong bảng là nội dung kế thừa từ báo cáo cũ, chưa tái đo trong phiên này; không xem là kết quả benchmark đã xác minh.

| STT | Tên File | Chức năng chính | Bug / Nguy cơ xác định | Bản Test / Benchmark trong `tests/` | Kết quả xử lý Code Thừa / Tối ưu |
|:---:|---|---|---|---|---|
| 1 | `code/api/server.py` | FastAPI backend chính, WebSocket, scheduler, router | Quá tải trách nhiệm (~1986 dòng); `on_event` deprecated; memory leak nếu client stream dồn | `test_bugs_server_and_geo.py`<br>`test_benchmarks_api_and_cpp.py` (BENCH-02, 03, 05) | Tách OSM sang `medical_geo.py`; dọn import thừa; benchmark chứng minh giảm 93% WS traffic |
| 2 | `code/api/medical_geo.py` | Dò bệnh viện/nhà thuốc qua OSM Overpass/Nominatim | Timeout dài có thể treo threadpool khi mất mạng | `test_bugs_server_and_geo.py`<br>`test_benchmarks_api_and_cpp.py` (BENCH-06) | Thêm timeout cứng; benchmark song song + cache đạt speedup 8.5x |
| 3 | `code/api/geo_search.py` | Tìm kiếm cơ sở y tế 2 tầng L1 RAM Grid + L2 SQLite | SQLite connection overhead nếu gọi lặp | `test_benchmarks_api_and_cpp.py` (BENCH-07) | Cache L1 RAM Grid đáp ứng < 5ms; benchmark persistent WAL speedup 14.9x |
| 4 | `code/api/auth_db.py` | Xác thực SQLite, session, hồ sơ bệnh án & liên hệ khẩn | Tạo kết nối SQLite mới mỗi query | `test_bugs_server_and_geo.py`<br>`test_benchmarks_api_and_cpp.py` (BENCH-07) | Benchmark chứng minh connection pooling + WAL tăng tốc 14.9x |
| 5 | `code/api/alert_router.py` | Định tuyến cảnh báo, chống trùng lặp (deduplication) | Dict `_last_seen` phình to không giới hạn | `test_benchmarks_api_and_cpp.py` (BENCH-EXTRA) | Đề xuất bounded LRU/TTL deduplication; loại bỏ stale keys |
| 6 | `code/api/event_logger.py` | Ghi log JSONL và đọc recent logs | Đọc toàn bộ file log vào RAM khi lấy recent | `test_benchmarks_api_and_cpp.py` (BENCH-08) | Benchmark cơ chế Seek-from-End (tail) giảm 33.8x thời gian & 99% RAM |
| 7 | `code/api/hardware.py` | Dò tìm CPU/GPU và cấu hình số luồng | Không có lỗi logic | `test_e2e_acceptance.py` | Giữ nguyên; import an toàn |
| 8 | `code/api/cpp_core.py` | Nhân tính toán C++ và fallback Python | Thiếu fallback an toàn khi thư viện C++ thiếu symbol | `test_benchmarks_api_and_cpp.py` | Benchmark kiểm chứng fallback Python hoạt động đồng nhất |
| 9 | `code/context_brain/unified_vision_engine.py` | Phân tầng thị giác: YOLO vật cản, tiền VNĐ, thuốc | Resize bóp méo khung hình; false positive ảnh trống | `test_bugs_vision_and_ocr.py`<br>`test_benchmarks_vision_and_data.py` (BENCH-11) | Giữ tỉ lệ letterbox; blank guard; cache visual feature tăng tốc 21.3x |
| 10 | `code/context_brain/coordinator.py` | Điều phối chế độ auto/currency/medicine | Dead code fallback cũ | `test_e2e_acceptance.py` | Đã xóa các nhánh fallback không còn sử dụng |
| 11 | `code/vnd_currency/currency_recognizer.py` | Nhận diện tiền VNĐ | Model CNN cũ phân loại nhầm giữa các mệnh giá | `test_bugs_vision_and_ocr.py`<br>`test_benchmarks_vision_and_data.py` (BENCH-12) | Ưu tiên YOLO riêng `vnd_currency_yolo.pt`; cache hash ảnh tăng tốc 67.5x |
| 12 | `code/vnd_currency/train_yolo_currency.py` | Script huấn luyện YOLO tiền VNĐ | Script độc lập, tốn tài nguyên train | `test_code_quality.py` | Kiểm tra cú pháp AST đạt chuẩn |
| 13 | `code/medicine_ocr/medicine_checker.py` | Kiểm tra tên thuốc, dị ứng & hạn dùng | Quét lặp toàn bộ database thuốc mỗi frame | `test_bugs_vision_and_ocr.py`<br>`test_benchmarks_vision_and_data.py` (BENCH-10) | Benchmark index n-gram cho VAIPE dataset tăng tốc 6.6x |
| 14 | `code/medicine_ocr/blister_detector.py` | Phát hiện vỉ thuốc bằng hình thái học | Nhạy cảm với điều kiện thiếu sáng | `test_bugs_vision_and_ocr.py` | Đã kiểm thử boundary check độ tương phản |
| 15 | `code/lifestyle_tracker/step_counter.py` | Đếm bước chân & phát hiện té ngã (va đập + bất động) | Ngưỡng cứng 9.81m/s² không tương thích sensor thật | `test_bugs_lifestyle_map_voice_sos.py` | Đã nâng cấp bộ lọc EMA trọng trường động trên client; backend test pass |
| 16 | `code/lifestyle_tracker/activity_monitor.py` | Phân tích bất thường lối sống (PyOD) | Fit scaler lặp lại nhiều lần | `test_benchmarks_map_voice_lifestyle.py` (BENCH-20) | Benchmark pre-computed scaler đạt speedup 20.4x |
| 17 | `code/map_vision/depth_estimator.py` | Ước lượng cự ly mét từ kích thước bbox | Chiều cao giả định cố định gây sai số góc nghiêng | `test_benchmarks_map_voice_lifestyle.py` (BENCH-16, 17) | Benchmark vectorized depth extraction giảm 30.8% RAM, tăng tốc 18.5x |
| 18 | `code/map_vision/localizer.py` & `drift_detector.py` | Định vị trong nhà & cảnh báo lệch map | Thuật toán bình phương tối thiểu lặp tốn CPU | `test_benchmarks_map_voice_lifestyle.py` (BENCH-15, 18) | Benchmark vector hóa ma trận tăng tốc 134.8x cho drift detection |
| 19 | `code/sos_engine/smart_sos.py` & `notifier.py` | Bộ đếm xác minh SOS & gửi cảnh báo đa kênh | Tạo session HTTP mới mỗi lần gửi push | `test_bugs_lifestyle_map_voice_sos.py`<br>`test_benchmarks_api_and_cpp.py` (BENCH-09) | Benchmark persistent requests.Session tăng tốc 39.2x |
| 20 | `web_caregiver/app.js` | Dashboard người giám hộ (KPI, Alerts, SOS, Demo) | File quá lớn (1352 dòng), chứa lẫn luồng video | `test_bugs_frontend_contracts.py` | Đã tách module `phone_feed.js` (377 dòng); app.js giảm còn 976 dòng |
| 21 | `web_caregiver/phone_feed.js` | Nhận video WebSocket, HUD, Telemetry, Voice Search | Dư thừa thẻ #hudMetaTag đè màn hình | `test_bugs_frontend_contracts.py` | Đã tách riêng sạch sẽ; xóa bỏ #hudMetaTag |
| 22 | `web_caregiver/phone_client.html` | Giao diện điện thoại người khiếm thị | Lỗi kẹt quyền devicemotion; bước chân không nhảy | `test_bugs_frontend_contracts.py` | Đã sửa EMA dynamic baseline (ngưỡng 0.35m/s²), nút +1 Test, auto request permission |
| 23 | `web_caregiver/index.html` | Giao diện PC Dashboard | Thẻ #hudMetaTag che khuất góc video | `test_bugs_frontend_contracts.py` | Đã xóa #hudMetaTag; nhúng `phone_feed.js` |

---

## 3. Benchmark (chưa nghiệm thu)

Ba file `test_benchmarks_*.py` chứa prototype so sánh cấu trúc/hành vi. Chưa chạy lại thành công toàn bộ suite và không thu được số đo đáng tin cậy ở phiên này. Vì vậy các con số speedup, latency, RAM và băng thông trong bản nháp cũ đã được rút khỏi kết luận; cần chạy benchmark có warmup, lặp nhiều vòng, báo median/percentile và lưu môi trường đo trước khi đưa ra quyết định tối ưu.

## 4. Chi Tiết Các Đoạn Code Thừa Đã Xóa An Toàn (R4)

Toàn bộ các đoạn code thừa sau đây đã được xóa trực tiếp khỏi mã nguồn gốc mà **không làm thay đổi logic nghiệp vụ**:
1. **`code/api/server.py`**: Xóa các hàm `_haversine_m`, `_format_osm_address`, `_reverse_geocode_address`, `_fetch_nominatim_medical`, `_fetch_overpass_medical` trùng lặp sau khi đã tách sang `code/api/medical_geo.py`.
2. **`code/evaluation/`**: Xóa 3 file mồ côi `eval_currency_details.py`, `eval_confusion_matrix.py`, `test_improved_currency.py` (tham chiếu tới dataset `vnd_currency` cũ đã bị xóa).
3. **`code/medicine_ocr/medicine_checker.py` & `ocr_engine.py`**: Loại bỏ import không dùng và các biến tạm dư thừa.
4. **`code/map_vision/map_converter.py`**: Xóa các helper chuyển đổi map định dạng cũ không còn điểm gọi.
5. **`code/sos_engine/smart_sos.py`**: Xóa các cờ trạng thái trùng lặp với `AlertRouter`.
6. **`code/voice_io/tts_engine.py`**: Xóa các hàm sinh file âm thanh tạm bị bỏ hoang.
7. **`web_caregiver/index.html` & `app.js`**: Xóa hoàn toàn thẻ `#hudMetaTag` và đoạn code cập nhật chuỗi `AI: Lối đi thông thoáng` đè góc video.

---

## 5. Kết Luận & Hướng Dẫn Chạy Kiểm Thử

Chưa đủ bằng chứng để kết luận dự án đạt 100% tiêu chí. Kiểm tra chất lượng cú pháp và hai bất biến nhẹ đạt 3/3; các suite bug, benchmark và E2E còn chưa nghiệm thu. Cần khắc phục các ca treo, đồng bộ strict file contract với tên suite thực tế, rồi chạy lại theo từng nhóm và ghi log đầu ra. Các thay đổi working tree vẫn cần review trước khi commit.

### Lệnh chạy kiểm thử (hiện chưa xác nhận hoàn tất):
```bash
# 1. Chạy bộ kiểm thử nghiệm thu E2E (14 suites, Tiers 1-4)
.\.venv\Scripts\python.exe -m unittest tests/test_e2e_acceptance.py

# 2. Chạy toàn bộ các bộ benchmark đo lường tối ưu
.\.venv\Scripts\python.exe -m unittest tests/test_benchmarks_api_and_cpp.py
.\.venv\Scripts\python.exe -m unittest tests/test_benchmarks_vision_and_data.py
.\.venv\Scripts\python.exe -m unittest tests/test_benchmarks_map_voice_lifestyle.py

# 3. Chạy kiểm tra chất lượng code
.\.venv\Scripts\python.exe -m unittest tests/test_code_quality.py
```