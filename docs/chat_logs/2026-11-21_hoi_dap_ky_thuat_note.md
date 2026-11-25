> **Ghi chú lịch sử — 21/11/2026:** Các câu trả lời dưới đây phản ánh trạng thái/thiết kế tại thời điểm ghi, không phải mô tả hiện trạng repo. Đối chiếu README, code và sơ đồ mới trước khi sử dụng.

1. đã có sơ đồ triển khai ui cho bên người giám hộ chưa
người bệnh(thiết bị chạy mô hình(nếu áp dụng thiết bị arduino))--> người giám hộ theo dõi chỉ số

=> [Trả lời 1]:
- Chưa có sơ đồ UI/wireframe chi tiết (các màn hình cụ thể của Dashboard Web/App người giám hộ) và chưa có code giao diện Web/App.
- Hiện mới có sơ đồ luồng dữ liệu kiến trúc tổng thể (`docs/diagrams/01_kien_truc_tong_the.md`) và luồng Smart SOS (`docs/diagrams/02_smart_sos_sequence.md`).
- Theo thiết kế: Thiết bị người bệnh (điện thoại hoặc sau này là Arduino/ESP32) -> Backend FastAPI -> Cơ sở dữ liệu Nhật ký -> Web/App Người giám hộ (hiển thị lịch uống thuốc 2 chiều, biểu đồ km/ngày, giờ ngủ/thức, cảnh báo bất thường và GPS + Hồ sơ y tế số khi có SOS).

2. nhận diện thuốc là nhận diện tên hay cả hình dạng?

=> [Trả lời 2]:
- Hiện tại thiết kế chỉ nhận diện CHỮ (tên thuốc, hàm lượng/liều dùng, hạn sử dụng) bằng PaddleOCR trên ảnh hộp thuốc, vỉ thuốc hoặc đơn thuốc; chưa có nhận diện hình dạng viên thuốc.

3. theo dõi lỗi sống gồm những thành phần nào?

=> [Trả lời 3]:
Gồm 4 thành phần chính (`y_tuong_vide_coding_chi_tiet.md` & `configs/medical_profile_sample.json`):
- Mức độ vận động hàng ngày: số km / bước chân mỗi ngày (so với mục tiêu, ví dụ 2.0 km/ngày).
- Khung giờ sinh hoạt: giờ thức dậy (kèm ngưỡng cho phép trễ) và giờ đi ngủ.
- Thời gian bất động ban ngày: đếm số phút không có chuyển động/tương tác (ví dụ ngưỡng 180 phút).
- Phát hiện bất thường bằng PyOD (IsolationForest / LOF): so sánh chuỗi thời gian để phát hiện lệch giờ dậy, giảm vận động đột ngột hoặc bất động lâu -> hỏi thăm sớm hoặc kích hoạt Smart SOS.
(Lưu ý: Trên nhánh `main` hiện tại `activity_monitor.py` mới kiểm tra ngưỡng bất động tĩnh, chưa tích hợp PyOD và giờ thức/ngủ).

4. dự án hiện tại chưa triển khai dạng arduino(tôi biết),chỉ test qua cam(khoảng cách,trích hình ảnh),mic(input âm thanh),loa(output) tận dụng từ máy tính
vậy cảm biến đo số bước đi/độ dài quãng đường đã đi làm như nào?

=> [Trả lời 4]:
Laptop/PC không có gia tốc kế (Accelerometer), con quay (Gyroscope) hay GPS như điện thoại/Arduino nên khi test trên máy tính có 2 cách:
- Cách 1 (Test logic & train PyOD): Tạo dữ liệu giả lập (CSV/JSON trong `train_data/raw/lifestyle_logs/`) hoặc gửi dữ liệu kịch bản qua API FastAPI.
- Cách 2 (Lấy cảm biến thật không cần Arduino): Dùng chính điện thoại của bạn gửi dữ liệu gia tốc (ax, ay, az) + GPS qua Wi-Fi (WebSocket/HTTP bằng trang web trình duyệt hoặc app như Sensor Logger / Phyphox) về Python trên laptop để tính bước chân và quãng đường.

-----------------------------------------
5. map file,ảnh để hiểu sơ đồ của nhà nơi các đồ vật được đặt
vậy camera AI làm sao biết mình đang đứng ở điểm nào so với map đã cho sẵn?

=> [Trả lời 5]:
- Thực tế trong code hiện tại (`drift_detector.py` trên `main` và `map_loader.py` trên nhánh remote), hệ thống mới lưu danh sách vị trí đồ vật trong map chứ CHƯA có thuật toán định vị vị trí người đứng (Indoor Localization).
- Để camera thường (không có LiDAR) biết mình đang đứng ở đâu trên map, có 3 hướng làm khả thi:
  1. Định vị theo mốc đồ vật (Landmark Triangulation - phù hợp nhất với stack hiện tại): MediaPipe nhận diện 2–3 vật cố định có sẵn trong map (ví dụ: cửa chính, bàn, tủ) + Depth-Anything-V2 đo khoảng cách mét và góc lệch trái/phải tới từng vật -> tính ngược ra tọa độ tương đối của người dùng trong phòng.
  2. Visual SLAM / ARCore / ARKit: Theo dõi sự dịch chuyển khung hình liên tục để bám vị trí người dùng so với điểm xuất phát ban đầu (ví dụ lúc đứng ở cửa).
  3. Mốc QR / AprilTag (dùng khi demo cần độ chính xác cao): Dán mã nhỏ tại cửa phòng/hành lang để camera quét qua là chốt lại đúng tọa độ, tránh bị trôi sai số.

6. việc nhận diện thuốc không phải 1 chuyện qua loa
có thể làm dạng vừa tra tên thuốc mà dự đoán hình ảnh là thuốc gì? 
có thể vừa machine learning huấn luyện để nhân biết+api nếu data huấn luyện chưa đủ nhiều?

=> [Trả lời 6]:
- Hoàn toàn được và rất nên làm theo kiến trúc Hybrid (đa lớp):
  1. Lớp 1 (OCR + Tra cứu chuẩn): Dùng PaddleOCR đọc tên thuốc, hàm lượng, HSD trên hộp/vỉ -> đối chiếu (fuzzy match) với CSDL thuốc/hồ sơ dị ứng. Chữ vẫn là thông tin bắt buộc để phân biệt đúng hàm lượng (ví dụ 250mg vs 500mg).
  2. Lớp 2 (ML nhận diện ảnh bao bì): Huấn luyện model phân loại ảnh/tìm ảnh tương đồng (MobileNet/EfficientNet hoặc Embedding) từ tập `train_data/raw/medicine_boxes/` để nhận ra hộp thuốc quen ngay cả khi chụp mờ, nghiêng hoặc bị che một phần chữ.
  3. Lớp 3 (Fallback bằng External AI API khi thiếu data): Nếu độ tự tin của OCR + ML local thấp, gửi ảnh qua Multimodal API (như Gemini Vision — vốn đã có khối `External AI API` trong sơ đồ tổng thể) để phân tích, rồi lưu lại kết quả làm dữ liệu huấn luyện dần cho model local.
- Lưu ý an toàn: Không nên chỉ nhìn hình dạng/màu viên thuốc rời để kết luận tên thuốc vì rất nhiều loại thuốc khác nhau có viên tròn trắng giống hệt nhau, rủi ro nhầm lẫn cao.

7. đánh giá 1 đối tượng khiếm thị có ổn định thông qua logic lối sống ở trên đã đủ và ổn chưa?

=> [Trả lời 7]:
- Ở mức demo phần mềm/NCKH thì hợp lý, nhưng để đánh giá ổn định ngoài thực tế thì CHƯA ĐỦ và dễ bị báo động giả. Cần bổ sung thêm:
  1. Phân biệt "đặt điện thoại trên bàn" với "bất động do sự cố": Kết hợp thêm trạng thái sạc pin, bật/tắt màn hình, tương tác app gần nhất và luôn phải hỏi thăm giọng nói 15–30s trước khi báo SOS.
  2. Đưa việc tuân thủ uống thuốc (bỏ liều / uống trễ) vào làm 1 chỉ số đánh giá lối sống.
  3. Baseline động theo từng người (7–14 ngày): Thói quen ngày thường khác cuối tuần, hoặc ngày mưa ít ra ngoài -> PyOD phải học theo chuỗi dài ngày thay vì chỉ so với 1 ngưỡng tĩnh trong file JSON.
  4. Check-in giọng nói ngắn cuối/đầu ngày để nắm trạng thái mệt mỏi chủ quan mà cảm biến bước chân không đo được.


8. hiện tại đang là dạng  demo dự án chưa áp dụng rộng
vậy nếu camera máy tính mờ thì kết nối với máy điện thoại tận dụng độ nét ổn nhỉ?
từ đó tận dụng độ rung,bước chân thông qua websocket hoặc phương thức nào đó ổn chứ?

=> [Trả lời 8]:
- Rất ổn và đây là mô hình chuẩn cho giai đoạn demo:
  - Laptop đóng vai trò Server xử lý AI (chạy FastAPI + Depth-Anything-V2 + PaddleOCR + faster-whisper + PyOD).
  - Điện thoại đóng vai trò Thiết bị thu thập (Sensor & Camera Client) kết nối cùng Wi-Fi với Laptop:
    + Truyền hình ảnh nét từ camera điện thoại về Laptop qua WebRTC (độ trễ thấp nhất) hoặc WebSocket / app IP Webcam / DroidCam khi test nhanh.
    + Truyền dữ liệu gia tốc kế, con quay hồi chuyển (đo bước chân, rung/té ngã) và GPS theo thời gian thực qua WebSocket (`ws://<ip-laptop>:8000/ws/sensors`) dưới dạng JSON.

9. tổng quan lại đã có bao nhiêu tính năng?

=> [Trả lời 9]:
Cần phân biệt giữa Thiết kế tổng thể và Code thực tế đang có trên nhánh `main`:

A. Theo thiết kế (`README.md` & `y_tuong_vide_coding_chi_tiet.md`): gồm 4 phân hệ lớn với 10 tính năng cốt lõi:
1. Định hướng & Thị giác (3 tính năng): Nhận diện đồ vật (MediaPipe), đo khoảng cách mét (Depth-Anything-V2), cảnh báo xê dịch đồ vật so với map.
2. Quản lý Thuốc (3 tính năng): Đọc hộp/đơn thuốc tiếng Việt (PaddleOCR), kiểm tra an toàn (dị ứng, hạn dùng, đúng đơn), nhắc uống thuốc 2 chiều & lưu nhật ký cho người thân.
3. Theo dõi Lối sống (2 tính năng): Thống kê km/bước đi và giờ ngủ/thức, phát hiện bất thường sinh hoạt (PyOD).
4. Smart SOS & Giọng nói (2 tính năng): Tương tác giọng nói tự nhiên/từ khóa SOS (faster-whisper + TTS), cảnh báo SOS đa tầng (xác minh 15–30s -> phát còi/đọc hồ sơ y tế tại chỗ + gửi GPS/hồ sơ theo thứ tự ưu tiên).

B. Thực tế code hiện tại trên nhánh `main`:
- Mới có bộ khung điều phối (`main_pipeline.py`), logic kiểm tra bất động cơ bản (`activity_monitor.py`), và các hàm khung/stub (`drift_detector.py`, `notifier.py`).
- Các module OCR, Voice, Depth, Live Camera đã được viết bản đầu ở nhánh remote `origin/feat/core-modules-and-live-camera` (cần chắt lọc ghép lại cho đúng định hướng mới).
- Các phần chưa có code: Backend FastAPI, mô hình PyOD, định vị trong nhà, và Giao diện Web/App cho người giám hộ.
