# Backlog vấn đề và hướng nghiên cứu

Tài liệu này gom nhóm ghi chú trong [`error/note.txt`](./error/note.txt). Các mục bên dưới là phản ánh, yêu cầu hoặc ý tưởng được ghi lại; không mặc định rằng chúng đã được xác minh hay triển khai. Thư mục `tests/` vẫn dành cho kiểm thử và báo cáo kiểm thử; README này giúp điều hướng backlog, không chuyển toàn bộ tài liệu/code dự án vào đây.

## Mức ưu tiên đề xuất

1. Camera, nhận diện và hiệu năng trên thiết bị.
2. SOS, cảnh báo và liên hệ khẩn cấp.
3. Cảm biến, GPS và bản đồ.
4. Dashboard, nhật ký và nhắc thuốc.
5. Tương thích Android và trải nghiệm giao diện.
6. Ý tưởng sản phẩm dài hạn.
7. Quy trình benchmark và demo.

Thứ tự là gợi ý để nghiên cứu; cần tái hiện và đo lường trước khi kết luận nguyên nhân.

### Nhãn công việc

- **[ĐƠN GIẢN]**: phạm vi nhỏ, có thể thực hiện bằng thay đổi tài liệu/giao diện hoặc bằng chứng đã có; ưu tiên làm trước.
- **[KHÓ - CÓ THỂ LÀM]**: cần phân tích/code trong repo nhưng không phụ thuộc thiết bị thật hay dịch vụ bên ngoài; có thể làm theo từng phần.
- **[KHÓ - ĐỂ SAU]**: phụ thuộc benchmark thiết bị, dữ liệu có nhãn, dịch vụ/credential bên ngoài hoặc đổi logic an toàn; hoãn tới khi có điều kiện xác minh.
- **[ĐÃ XONG]**: đã thực hiện trong code/tài liệu; đường dẫn được nêu kèm. Khi hoàn tất thêm việc, đổi nhãn ngay và ghi changelog.

## 1. Camera, nhận diện và hiệu năng

### Vấn đề được ghi nhận

- **[ĐÃ XONG MỘT PHẦN] [KHÓ - CÓ THỂ LÀM]** Đã rà code capture → JPEG/WebSocket → worker AI → HUD; HUD không còn cấp lại backing buffer khi kích thước không đổi, depth localization chỉ chạy khi đủ ≥3 mốc map và tối đa mỗi 1,5 giây; minimap chỉ ở dashboard, bỏ khỏi phone. **[KHÓ - ĐỂ SAU]** đo encode, inference từng stage, FPS render và round-trip trên điện thoại thật. Chi tiết ở [`bao_cao_camera_fps_va_dataset_thuoc.md`](./bao_cao_camera_fps_va_dataset_thuoc.md).
- **[KHÓ - ĐỂ SAU]** Các model tiền, thuốc và YOLO đôi lúc đổi qua lại hoặc nhận nhầm; xác nhận nguyên nhân cần bộ mẫu có nhãn và chạy thiết bị.
- **[KHÓ - ĐỂ SAU]** Ghi chú cho biết kết quả iPhone ở mức quan sát 60–80% và Android kém mượt hơn; cần benchmark chuẩn hóa, không dùng con số này như accuracy.

### Hướng kiểm tra

- **[ĐÃ XONG] [ĐƠN GIẢN]** Tạo mẫu ghi nhận lỗi camera bên dưới để các lần kiểm thử có đủ thông tin tái hiện.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Rà soát logic điều phối:** `process_frame_auto()` trong `code/context_brain/unified_vision_engine.py` ở Auto gọi obstacle, medicine và currency trong cùng một frame. Kết quả có thể chứa nhiều nhóm box; câu thông báo ưu tiên vật cản nguy hiểm, rồi tiền, rồi thuốc. Thuốc/tiền được làm mượt riêng: cần ít nhất 2 lần khớp trong cửa sổ 0,60 giây, IoU tối thiểu 0,30; kết quả đã xác nhận có thể được giữ 0,50 giây. Đây là thông số logic, không phải số đo accuracy. Vì vậy hiện tượng nhiều loại box/nhảy lời thông báo có thể đến từ pipeline song song và ưu tiên phát ngôn, nhưng chưa kết luận được nguyên nhân nhận nhầm cụ thể nếu chưa tái hiện.
- **[KHÓ - ĐỂ SAU]** Tách lỗi dữ liệu/model khỏi lỗi điều phối, ngưỡng và overlay bằng benchmark có nhãn.
- **[KHÓ - ĐỂ SAU]** Benchmark riêng từng model và luồng tích hợp trên nhiều cấu hình Android/iPhone, gồm thiết bị cấu hình thấp.
- **[ĐÃ XONG MỘT PHẦN] [KHÓ - CÓ THỂ LÀM]** Kiểm kê hai nguồn thuốc ở Downloads: nguồn nhỏ 99 ảnh/320 box có 24 box vượt biên; nguồn lớn 5.759 ảnh pill train ghép label được nhưng có 3.743 label mồ côi, test pill 1.500 ảnh thiếu nhãn. Chưa chép dữ liệu vào repo do chưa đủ bốn lớp và cần xác minh quyền/PII; xem [`đánh giá dataset và sơ đồ model`](./bao_cao_camera_fps_va_dataset_thuoc.md#2-kiểm-kê-hai-nguồn-dataset-thuốc).
- **[ĐÃ XONG] [ĐƠN GIẢN]** Chốt các trường báo cáo benchmark camera bên dưới; **[KHÓ - ĐỂ SAU]** thu thập đủ dữ liệu trên thiết bị để tính các chỉ số đó.

#### Mẫu ghi nhận lỗi camera

Sao chép mẫu này cho mỗi ca tái hiện. Không đính kèm ảnh/video có dữ liệu cá nhân hoặc vị trí thật.

```text
Ngày/giờ:
Thiết bị, phiên bản OS:
Trình duyệt, phiên bản:
URL và giao thức (HTTP/HTTPS):
Mạng (Wi-Fi/4G/5G; chất lượng nếu biết):
Model/chế độ đang chạy:
Điều kiện thử (vật thể, ánh sáng, chuyển động):
Các bước tái hiện:
Kết quả mong đợi:
Kết quả thực tế (kèm mã lỗi/log đã loại dữ liệu nhạy cảm):
FPS trung vị / thấp nhất:
Độ trễ nhận diện p50 / p95 (ms):
Tần suất khung nhận diện sai hoặc nhảy model:
Số lần chạy và số lần lỗi:
```

#### Trường báo cáo benchmark camera

- Ghi model/chế độ, thiết bị, OS, trình duyệt, độ phân giải, điều kiện ánh sáng và loại kết nối.
- Báo cáo FPS trung vị/thấp nhất, độ trễ p50/p95, số lần chạy, số lần nhận nhầm và số lần nhảy model.
- Dùng cùng bộ mẫu có nhãn và cùng quy trình giữa các lần so sánh; báo riêng từng lớp và không gộp kết quả demo với dữ liệu kiểm định.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM]** Tạo bảng ghi từng frame/lần chạy tại [`camera_benchmark_template.csv`](./camera_benchmark_template.csv); giữ nguyên giá trị trống cho tới khi đo thiết bị thật. **[KHÓ - ĐỂ SAU]** Chạy đo và tổng hợp chỉ số khi có điện thoại, bộ mẫu đã gán nhãn và cách lấy latency nhất quán.

#### Quy trình chạy benchmark trên thiết bị

1. Chọn và ghi mã bộ mẫu có nhãn; dùng cùng cảnh/vật thể và thứ tự thử khi so sánh phiên bản. Không đưa ảnh có khuôn mặt, hồ sơ y tế hoặc vị trí riêng tư vào repo.
2. Ghi cấu hình thiết bị, OS, trình duyệt, độ phân giải, mode, ánh sáng và mạng vào mỗi dòng CSV. Mỗi `run_id` là một lượt chạy; mỗi `frame_id` là một khung được đánh giá trong lượt đó.
3. Ghi nhãn thật và nhãn dự đoán theo cùng quy ước lớp; ghi TP/FP/FN theo từng lớp. Định nghĩa latency nhất quán (từ lúc chụp/gửi frame đến lúc nhận kết quả UI) và giữ nguyên cả khi so sánh.
4. Mỗi lượt ghi FPS camera và trạng thái `model_switch` (`yes`/`no`); không trộn frame warm-up với frame đo, và ghi rõ cách loại warm-up trong `notes`.
5. Tính median/min FPS, p50/p95 latency và precision/recall theo từng lớp từ các dòng hợp lệ. Báo số lượt, số frame bị lỗi/thiếu và cấu hình thiết bị; không điền kết quả ước lượng thay cho số đo.

## 2. SOS, cảnh báo và liên hệ khẩn cấp

- **[KHÓ - ĐỂ SAU] Email SOS:** ghi chú báo không gửi được email. Cần nhà cung cấp, credential và gửi thử có kiểm soát; email lưu trong hồ sơ không có nghĩa là thư đã được gửi.
- **[KHÓ - ĐỂ SAU] Thời gian phản hồi:** thay đổi điều kiện xác minh khi gia tốc tăng bất thường có thể gây báo giả/bỏ sót; cần kiểm thử cảm biến thực trước khi sửa hành vi SOS.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Loại bỏ luồng diễn tập khỏi giao diện live:** các nút SOS/dị ứng DEMO, reset demo, endpoint ghi sự kiện giả và map nhà mockup đã được gỡ. Nhật ký chỉ hiển thị sự kiện phát sinh từ luồng hoạt động.
- **[ĐÃ XONG] [ĐƠN GIẢN] Giao diện SOS điện thoại:** banner va chạm được thu gọn thành chấm đỏ và dòng “Va chạm phát hiện · Đang xác minh SOS” đặt trên khung camera; không khẳng định đã gửi SOS. Mã tại [`web_caregiver/phone_client.html`](../web_caregiver/phone_client.html).
- **[ĐÃ XONG] [ĐƠN GIẢN] Cơ sở y tế gần nhất:** dashboard tự dò khi SOS đang xác minh/leo thang và có GPS; giới hạn lặp cùng vị trí trong 60 giây. Nút dò thủ công vẫn dùng được. Mã tại [`web_caregiver/app.js`](../web_caregiver/app.js).
- **[KHÓ - ĐỂ SAU] Liên lạc:** gọi người giám hộ, SMS/Telegram và chọn liên hệ theo vị trí cần dịch vụ ngoài, quyền riêng tư và kiểm thử riêng.

## 3. Cảm biến, GPS và bản đồ

- **[KHÓ - ĐỂ SAU] Bộ đếm bước:** cần đối chiếu với số đếm thủ công/thiết bị tham chiếu ở nhiều kiểu mang điện thoại.
- **[KHÓ - ĐỂ SAU] Gia tốc kế:** cần đo dao động khi đứng yên, kiểm tra baseline và lọc nhiễu trên nhiều thiết bị.
- **[ĐÃ XONG] [ĐƠN GIẢN] GPS trên dashboard:** kiểm tra code; sai số hiển thị bằng mét từ `accuracy_m`, bên cạnh nguồn và thời điểm cập nhật. **[KHÓ - ĐỂ SAU]** Đánh giá độ chính xác thực tế trong nhà/ngoài trời. Mã tại [`web_caregiver/app.js`](../web_caregiver/app.js).
- **[ĐÃ XONG MỘT PHẦN] [KHÓ - CÓ THỂ LÀM] Minimap dashboard trong nhà:** minimap tròn chỉ phủ góc dưới preview camera dashboard; phone không có minimap. Map lấy từ JSON đo thật qua `ECHOCARE_INDOOR_MAP`, cuộn theo vị trí. Depth localization chỉ thử khi thấy ít nhất 3 mốc map và giới hạn một lượt/1,5 giây; thiếu cấu hình/dữ liệu thì ẩn marker. **[KHÓ - ĐỂ SAU]** đo độ chính xác/tải FPS trong nhà trên thiết bị thật. GPS ngoài trời không được chiếu lên map phòng.
- **[KHÓ - ĐỂ SAU]** Tạo map đo thực và tích hợp tọa độ trong nhà cần quy trình khảo sát, hiệu chuẩn camera/cảm biến và kiểm thử nhiều phòng.

- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Không điền dữ liệu cá nhân/lối sống mẫu:** tài khoản mới có hồ sơ y tế trống; KPI ban đầu hiển thị “Chưa có dữ liệu”; thiếu model độ sâu trả kết quả không xác định thay vì khoảng cách 2m cố định.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Synthetic training chỉ chạy khi yêu cầu rõ:** bỏ tự sinh CSV synthetic khi mặc định bị thiếu; vẫn giữ công cụ tạo dữ liệu và benchmark ngoại tuyến.

## 4. Dashboard, nhật ký và nhắc thuốc

- **[ĐÃ XONG] [ĐƠN GIẢN] Nhật ký:** log WebSocket hiển thị kênh, sự kiện, giờ và số trường; payload JSON được thu gọn dưới “Xem dữ liệu sự kiện” để tránh dồn một chuỗi dài vào danh sách. Mã tại [`web_caregiver/app.js`](../web_caregiver/app.js) và [`web_caregiver/styles.css`](../web_caregiver/styles.css).
- **[ĐÃ XONG] [ĐƠN GIẢN] Theo dõi cảm biến:** đối chiếu code; bước chân, gia tốc, tư thế và telemetry có trên tab **Camera AI** của dashboard. Chưa thêm card trùng ở Tổng quan. Độ chính xác số đo vẫn **[KHÓ / CHƯA KIỂM CHỨNG]** trên thiết bị thật. Mã giao diện tại [`web_caregiver/index.html`](../web_caregiver/index.html).
- **[ĐÃ XONG MỘT PHẦN] [KHÓ - CÓ THỂ LÀM] Lịch sử quét:** mục lịch sử gần đây đã bỏ khỏi giao diện thuốc. Rà soát hiện không thấy file lịch sử quét trong `configs/`; log backend vẫn giữ vì được dùng cho KPI cảnh báo và nhật ký sự kiện. Chưa xóa lưu trữ backend.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Nhắc thuốc theo lịch:** backend kiểm tra giờ 24 giờ `HH:MM`, loại bỏ giờ sai định dạng/trùng ở API và form; giao diện phân biệt lịch hợp lệ, thiếu giờ và lịch cũ lỗi. Scheduler dùng đồng hồ máy chủ, chỉ chạy khi backend hoạt động; điện thoại phải kết nối để nhận thông báo. Mã: [`code/api/server.py`](../code/api/server.py), [`web_caregiver/index.html`](../web_caregiver/index.html), [`web_caregiver/app.js`](../web_caregiver/app.js).
- **[KHÓ - ĐỂ SAU]** Xác nhận đã uống, xử lý liều bỏ lỡ, múi giờ/lịch lặp và quản lý tạm dừng cần thiết kế luồng đầy đủ trước khi bổ sung.

## 5. Tương thích Android và trải nghiệm giao diện

- **[ĐÃ XONG] [ĐƠN GIẢN] Mẫu ghi nhận Android:** mẫu lỗi camera phía trên có trường thiết bị/OS, trình duyệt, URL/giao thức, mạng và bước tái hiện. **[KHÓ - ĐỂ SAU]** Thu thập và xác minh ca lỗi trên từng máy Android.
- **[KHÓ - ĐỂ SAU] Hiệu năng Android:** đo riêng FPS camera, độ trễ nhận diện và cập nhật marker trên các thiết bị.
- **[ĐÃ XONG MỘT PHẦN] [ĐƠN GIẢN] Độ rối giao diện:** đã thu gọn cảnh báo SOS trên màn hình điện thoại và payload log trong dashboard. Rà soát/tái cấu trúc toàn bộ điều hướng, card và luồng SOS vẫn còn.
- **[KHÓ - ĐỂ SAU] Tìm đồ vật bằng giọng nói:** kích hoạt tự động bằng tiếng Việt cần nhận dạng nền, chỉ báo nghe, cách hủy và quản lý quyền microphone.

## 6. Ý tưởng sản phẩm dài hạn (chưa xác minh triển khai)

- **[KHÓ - ĐỂ SAU]** Mô tả không gian trước camera bằng giọng nói, tổng hợp vật thể và ngữ cảnh.
- **[KHÓ - ĐỂ SAU]** Hỏi đáp bằng giọng nói qua nguồn web/dịch vụ ngoài.
- **[KHÓ - ĐỂ SAU]** Gọi điện bằng lệnh giọng nói tới liên hệ đã đăng ký; cần xác định dịch vụ phù hợp với Việt Nam.

## Quy tắc lọc và cập nhật tài liệu

Áp dụng cả [`plan.md`](../plan.md) và [`quy_tac_lam_viec.md`](../quy_tac_lam_viec.md) khi rà soát backlog, benchmark và chuẩn bị tài liệu:

- Đối chiếu nội dung với mã nguồn; gắn trạng thái rõ ràng: **đã triển khai**, **đang triển khai**, **mô phỏng**, **chưa triển khai** hoặc **chưa kiểm chứng**.
- Chỉ mô tả luồng là thời gian thực sau khi đã xác định nguồn dữ liệu, quyền truy cập, điều kiện mạng và cách xử lý lỗi; phân biệt dữ liệu thật với mẫu, cache hoặc mô phỏng.
- Không suy ra độ chính xác thực tế từ unit test. Với lỗi phụ thuộc thiết bị, cảm biến, camera, mạng hoặc trải nghiệm sử dụng, cần có điều kiện chạy và bước tái hiện đáng tin cậy trước khi kết luận hay sửa theo nguyên nhân phỏng đoán.
- Loại thông tin lỗi thời, chi tiết môi trường cục bộ không cần thiết và tuyên bố chưa có minh chứng; ghi nguồn cho dữ kiện bên ngoài và bảo toàn ghi nhận bản quyền/tác giả.
- Khi thay đổi hành vi tính năng, đồng bộ README, tài liệu kỹ thuật và [`docs/DANH_SACH_TINH_NANG.md`](../docs/DANH_SACH_TINH_NANG.md). Chỉ thêm tính năng vào danh sách sau khi xác nhận tính năng đã được triển khai trong mã nguồn; không ghi ý tưởng hoặc tính năng suy đoán như chức năng hiện có.
- Ghi thay đổi tài liệu và mã nguồn vào `docs/CHANGELOG_CODE.md` theo quy ước dự án. Không đưa thông tin cá nhân, hồ sơ y tế, khóa API hoặc GPS thật vào tài liệu, ảnh demo hay kho mã nguồn.
- Tuân thủ quy tắc làm việc của nhóm khi phối hợp người và AI: lưu ngắn gọn các phiên quan trọng vào `docs/chat_logs/`; làm việc trên nhánh phụ, không push trực tiếp lên `main`; tự rà soát nội dung trước khi chốt. Trước khi đưa thư viện/repo bên thứ ba vào dự án, kiểm tra giấy phép và lưu README đánh giá trong `docs/repo_reviews/`.

## 7. Benchmark và demo ở hội trường

- **[ĐÃ ĐO] Model tiền VNĐ (changelog 23/11):** 1.922 ảnh chụp thật, 6 mệnh giá; Val accuracy 96,53%, Test accuracy 95,49%, Macro F1 0,9547, độ trễ CPU 3,08 ms. Chỉ là kết quả lần đánh giá đó, không đại diện dữ liệu ngoài tập kiểm định. Nguồn: [`docs/CHANGELOG_CODE.md`](../docs/CHANGELOG_CODE.md).
- **[ĐÃ ĐO] YOLO tiền VNĐ (changelog 26/11):** checkpoint 6,47 MB, mAP50 51,1% tại epoch 1, khoảng 20,6 ms/ảnh CPU. Benchmark lần chạy cụ thể; cấu hình CPU cần được bổ sung trước khi so sánh. Nguồn: [`docs/CHANGELOG_CODE.md`](../docs/CHANGELOG_CODE.md).
- **[ĐÃ ĐO] YOLO tiền VNĐ trên validation (29/11):** chạy checkpoint hiện có trên 2.391 ảnh/2.424 box, CPU Ryzen 7 7730U, Ultralytics 8.4.216, PyTorch 2.15.0+cpu, `imgsz=416`, batch 8. Precision 39,89%, recall 71,05%, mAP50 51,11%, mAP50–95 43,69%; inference 24,69 ms/ảnh (~40,5 FPS suy luận model). Bảng theo lớp và giới hạn ở [`camera_benchmark_report.md`](./camera_benchmark_report.md). Đây là validation offline, không phải FPS camera/điện thoại.
- **[ĐÃ CHẠY] Kiểm thử hồi quy (27/11):** quality/vision/lifestyle/frontend 35/35; server/geo 10 pass, 1 skip do DLL native cũ. HTTP app/worker chưa xác minh vì treo; benchmark chưa đo lại. Đây không phải độ chính xác sản phẩm. Nguồn: [`tests/bao_cao_ra_soat.md`](./bao_cao_ra_soat.md) và [`docs/CHANGELOG_CODE.md`](../docs/CHANGELOG_CODE.md).
- Không dùng con số “iPhone 60–80%” trong note như accuracy: chưa rõ đại lượng, tập mẫu và cách đo. Cần benchmark thiết bị có quy trình và dữ liệu được mô tả trước khi đưa ra kết luận định lượng.
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM]** Chuẩn bị CSV/quy trình benchmark camera và chạy validation offline cho YOLO tiền VNĐ; **[KHÓ - ĐỂ SAU]** đo FPS/độ trễ end-to-end trên thiết bị thật với bộ mẫu có nhãn.
- **[ĐÃ XONG MỘT PHẦN] [KHÓ - CÓ THỂ LÀM] Giới hạn luồng phone:** `/ws/phone_stream` chỉ cấp một slot trong một process; máy thứ hai nhận thông báo, không gửi stream và tự thử lại sau 5 giây. Socket cũ được dọn trong `finally`; lỗi gửi lệnh từ dashboard đóng socket để luồng dọn slot đúng chỗ. **[KHÓ - ĐỂ SAU]** Kiểm thử hai thiết bị đồng thời và xác nhận hành vi trên trình duyệt thật; khóa này không điều phối nhiều worker/process. Mã: [`code/api/server.py`](../code/api/server.py), [`web_caregiver/phone_client.html`](../web_caregiver/phone_client.html); giao thức: [`docs/04_giao_thuc_cam_bien_dien_thoai.md`](../docs/04_giao_thuc_cam_bien_dien_thoai.md).
- **[ĐÃ XONG] [KHÓ - CÓ THỂ LÀM] Rà soát vị trí tài liệu:** hiện tài liệu nghiên cứu/sơ đồ nằm trong `docs/`; `tests/` chỉ giữ README backlog, ghi chú nguồn và ảnh đính kèm. Không cần di chuyển hàng loạt lúc này.

## Tài liệu liên quan

- [Ghi chú gốc](./error/note.txt)
- [Báo cáo rà soát hồi quy](./bao_cao_ra_soat.md)
- [Báo cáo đánh giá chuyên sâu](./bao_cao_danh_gia_chuyen_sau.md)
- [Báo cáo review code](./bao_cao_review_code.md)
