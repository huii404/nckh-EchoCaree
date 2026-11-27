# Báo cáo rà soát mã nguồn EchoCare — cập nhật 27/11/2026

## Tóm tắt

Đã xử lý các phát hiện hồi quy đã xác nhận trên server/API, định vị trong nhà, đo cự ly/cảnh báo, theo dõi bước/ngã, OCR vỉ thuốc và xử lý dữ liệu/benchmark. Regression suites đang kiểm tra hành vi mong đợi; benchmark và đánh giá chính xác mô hình chưa được chạy lại.

| Bộ kiểm thử | Kết quả | Ghi chú |
|---|---:|---|
| `test_code_quality.py` + vision/OCR + lifestyle/map/SOS + frontend | 35/35 pass | Dùng `.venv`; tổng hợp chạy lại sau chỉnh sửa cuối. |
| Các lớp độc lập trong `test_bugs_server_and_geo.py` | 10 pass, 1 skip | Skip test native vì DLL có sẵn cũ hơn `echocaree_core.cpp`; cần rebuild để xác minh mã C++. |
| Server class tests S01–S13 | Chưa hoàn tất | S02, S04, S05, S09, S10, S12 đã chạy riêng pass; S07/S08 và một số ca liên quan bị treo khi chạy harness trong sandbox. S06 loop worker cũng không hoàn tất. Không tính là pass. |
| Benchmarks | Chưa đo | Báo cáo không giữ các số speedup cũ làm kết quả đã xác minh. |

## Những sửa đổi chính

- **Server/API:** Tắt webhook mặc định trỏ sai; lấy thuốc từ profile cấu hình hiện hành; không đếm bước lần hai khi client đã gửi tổng bước; reset trạng thái tìm kiếm khi đổi mục tiêu; xử lý tọa độ `x_m/y_m`; gửi nhắc thuốc qua router với metadata; kiểm tra ngưỡng cảnh báo ngã và kích hoạt SOS qua helper.
- **Map và cự ly:** Từ chối kích thước phòng/toạ độ NaN, vô hạn, boolean hoặc không hợp lệ; xử lý map thiếu danh sách landmark; serialize các lời gọi native drift detector; sửa fallback khi numpy không khả dụng.
- **Lifestyle:** Kiểm tra mẫu sensor hữu hạn và timestamp; khởi tạo lại cửa sổ phát hiện ngã; tránh đếm bước khi telemetry từ client đã có số bước; xử lý cấu hình/threshold bất thường và ép kiểu cột dữ liệu train sau xác thực.
- **Vision/OCR:** Ưu tiên candidate vỉ thuốc gắn với bàn tay, loại vùng trùng mặt; giữ fallback cự ly; dataset cache VAIPE lỗi bị loại; file nguồn thiếu không bị tính thành lớp lệch.
- **C++/benchmark:** `tc_pop` giữ packet khi buffer output quá nhỏ; Python depth helper kiểm tra shape trước khi gọi DLL; metric chưa có dữ liệu trả `None`/N/A thay vì số 0 giả.
- **Regression tests:** Chuyển assertion từ lỗi cũ sang hành vi mong đợi, bỏ khởi động `TestClient` trong ca chỉ cần kiểm tra route contract; kiểm tra deep merge snapshot trực tiếp để tránh thao tác `os.replace` ngoài workspace.

## Giới hạn và việc còn lại

1. Chạy lại các case server HTTP/worker trên môi trường tương thích sau khi xử lý được vấn đề treo harness; hiện chưa thể xác nhận toàn bộ suite `test_bugs_server_and_geo.py`.
2. Build lại `code/api/echocaree.dll` từ `echocaree_core.cpp`, sau đó chạy test native `tc_pop`.
3. Chạy bộ benchmark có warmup và nhiều vòng đo nếu cần quyết định tối ưu; hiện không có kết quả benchmark mới.
4. Cảnh báo FastAPI `on_event` deprecated vẫn còn; chưa chuyển lifecycle sang lifespan handler trong lượt này.

Các thay đổi mã nguồn/tests/tài liệu ở working tree chưa commit hoặc push. File `y_tuong_vide_coding.docx` đang bị xóa và file untracked `t --count HEAD` được giữ nguyên, không đưa vào phạm vi thay đổi.
