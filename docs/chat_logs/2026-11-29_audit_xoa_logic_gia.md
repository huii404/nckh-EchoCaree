# Báo cáo rà soát file lớn, code thừa và logic giả

- **Ngày:** 2026-11-29
- **Phạm vi tập trung:** `code/api/server.py` (1.939 dòng), `code/context_brain/unified_vision_engine.py` (1.025 dòng), `web_caregiver/app.js` (1.008 dòng), `code/main_pipeline.py` (143 dòng); rà thêm các tiện ích map, log và benchmark có dấu hiệu demo/synthetic.
- **Sau khi xóa helper:** `server.py` 1.938 dòng, `unified_vision_engine.py` 1.022 dòng, `map_converter.py` giảm 21 dòng; đây chỉ là số dòng, không phải thước đo chất lượng hay hiệu năng.
- **Nguyên tắc:** chỉ xóa khi có thể chứng minh không có call-site hoặc dữ liệu đó là giả lập trong luồng runtime; giữ lại generator/fixture có caller rõ trong benchmark/train. Không chạy test suite.

## Đã xóa trong lượt này

1. `code/context_brain/unified_vision_engine.py`: bỏ `UnifiedVisionEngine._empty_currency_result()` (trước đây dòng 274). `rg -n "_empty_currency_result" .` chỉ tìm thấy định nghĩa, không có lời gọi hay tham chiếu trong repo. Hàm chỉ trả một dict mặc định và không tham gia nhánh inference hiện tại.
2. `code/api/server.py`: bỏ biến cục bộ `dead_camera` (trước đây trong `broadcast_camera_reminder()`, khoảng dòng 400). Biến được gán `[]` nhưng không được đọc, thêm phần tử hay dùng để dọn socket; việc gửi vẫn do `_broadcast_websocket()` thực hiện.
3. `code/map_vision/map_converter.py`: bỏ `generate_sample_csv_template()` (trước đây dòng 205). `rg` chỉ thấy định nghĩa; không có caller trong repo. Hàm chứa tọa độ phòng/landmark demo có thể bị nhầm là map thật. Giữ lại parser, validator và writer vì validator được `localizer.py` và `drift_detector.py` gọi.

Đây là các dọn dẹp hành vi không đổi theo đường đi dữ liệu đang có. Không xóa handler, endpoint hay model path dựa trên kích thước file hoặc tên hàm.

## Các logic demo/runtime giả đã được loại trước đó trong working tree

- Dashboard không còn handler nút diễn tập SOS/dị ứng/reset demo; route reset demo đã bị gỡ. Đối chiếu `web_caregiver/app.js`, `web_caregiver/index.html` và `code/api/server.py`: không còn `btnResetDemo`, `simAllergyMed`, `simFallSos` hoặc `/api/v1/demo/reset` trong runtime.
- `web_caregiver/house_map_mockup.js` đã bị xóa; map nhà minh họa không còn dùng để chiếu GPS thật.
- Trạng thái ban đầu không còn điền lịch sử đi bộ, giờ thức dậy, tuân thủ thuốc hay điểm sức khỏe giả. Khi chưa có nguồn dữ liệu, UI/runtime biểu thị chưa có/UNKNOWN.
- Ảnh trống hoặc kết quả không có khoảng cách không còn được chuyển thành kết luận “lối đi an toàn”; API trả trạng thái chưa đủ dữ liệu.
- Tự sinh CSV/ảnh synthetic khi train thiếu dữ liệu đã được chuyển sang tùy chọn rõ ràng `--regenerate-synthetic`; mặc định yêu cầu dữ liệu đầu vào.
- `code/main_pipeline.py` không còn khối `if __name__ == "__main__"` chạy kịch bản trình diễn với tọa độ vật thể và hồ sơ mẫu.

Các điểm trên được xác nhận bằng diff của các file runtime và tìm kiếm tên route/handler trong repo. Một số ghi nhận thuộc thay đổi đã có trong working tree trước lượt dọn hai mục nhỏ ở phần trên; báo cáo ghi lại trạng thái audit hiện tại, không khẳng định các chỉnh sửa đó đều phát sinh trong lượt hiện tại.

## Logic có chữ demo/synthetic nhưng được giữ lại

| Thành phần | Bằng chứng sử dụng | Quyết định |
|---|---|---|
| `code/context_brain/unified_vision_engine.py`: `dummy = np.zeros(...)` rồi `model.predict(...)` ở init model | Lệnh `predict` chạy một frame đen ngay sau nạp YOLO để khởi tạo/warm-up; đây không phải kết quả giả trả cho người dùng. | Giữ; xóa có thể làm lần inference đầu chậm hơn. |
| `code/lifestyle_tracker/simulate_phone_sensors.py` | `code/lifestyle_tracker/benchmark_lifestyle.py` import các hàm sinh trace và gọi chúng trong `evaluate_step_and_fall()`/benchmark phát hiện té ngã. | Giữ như fixture benchmark ngoại tuyến; không dùng làm telemetry thật của điện thoại. |
| Generator ảnh synthetic trong `train_medicine_classifier.py` và `train_currency.py` | Là nhánh tạo dữ liệu huấn luyện rõ ràng, có cờ `--regenerate-synthetic`; kiểm thử pipeline cũng kiểm tra cờ này. | Giữ; mặc định không sinh và cần gắn nhãn synthetic khi dùng kết quả. |
| `code/api/event_logger.py::DemoEventLogger` | Server khởi tạo và gọi để lưu event JSONL và snapshot dùng bởi dashboard. | Giữ chức năng lưu trữ; tên class/mô tả “Demo” hơi rộng nghĩa nhưng chưa phải bằng chứng logic giả. |

## Kết quả rà soát file lớn

- `server.py`: các route HTTP/WebSocket có decorator hoặc được gọi từ worker; không thấy route lớn nào chỉ là code chết đủ căn cứ để xóa. File vẫn trộn API, scheduler, persistence và WebSocket; tách module là refactor riêng, rủi ro cao hơn dọn code chết.
- `unified_vision_engine.py`: các nhánh phát hiện, ổn định box, Auto và tìm vật thể có call-site; giữ. Chỉ bỏ helper `_empty_currency_result()` không có tham chiếu.
- `app.js`: phần lớn là render state và event handlers gắn với ID trong HTML; các handler diễn tập đã gỡ trước đó. Không xóa tiện ích chỉ vì chưa thấy tên hàm trong grep do event wiring/dynamic DOM.
- Không phát hiện thêm code runtime giả/đoạn lớn không có bằng chứng sử dụng qua lần tìm kiếm có mục tiêu này. Đây là rà soát tĩnh theo phạm vi, không phải chứng minh toàn repo không còn code chết.

## Cách kiểm chứng và giới hạn

- Dùng `rg` đối chiếu định nghĩa và call-site trên toàn repo; đọc các nhánh khởi tạo model, endpoint và benchmark liên quan.
- Sau khi xóa, xác nhận lại không còn `_empty_currency_result`, `dead_camera`, `generate_sample_csv_template`, nút/route demo được nêu ở trên; xem diff và `git diff --check`.
- Không chạy unit/integration test hoặc benchmark theo yêu cầu làm việc hiện tại. Chưa xác minh trên thiết bị thật.
- Trước khi kết luận xóa thêm, cần phân tích call graph đầy đủ, import động, entrypoint và hợp đồng API; không xóa synthetic fixture vốn đang dùng cho benchmark/train.
