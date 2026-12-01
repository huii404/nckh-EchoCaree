# TÀI LIỆU KỸ THUẬT CHI TIẾT (`nckh-EchoCaree`): NỀN TẢNG WEB – APP – PYTHON ML HỖ TRỢ NGƯỜI KHIẾM THỊ & BỘ NÃO ĐIỀU PHỐI NGỮ CẢNH

> **Tên dự án chính thức:** **`nckh-EchoCaree`** — bao quát Thị giác không gian, An toàn Thuốc, Tài chính VNĐ, Bộ não Điều phối Ngữ cảnh & An toàn Smart SOS.

## 1. Định hướng Sản phẩm (Thuần Phần mềm – Web – App, Khả thi cao)

Dự án tập trung giải quyết bài toán tự chủ sinh hoạt và an toàn cho người khiếm thị sống độc lập bằng **Web, Mobile App và Python Machine Learning** trên chính chiếc điện thoại hoặc camera sẵn có — **không phụ thuộc vào thiết bị y tế đo bên trong cơ thể** (đã loại bỏ nhịp tim, huyết áp, tiếng ho, đồng hồ chuyên dụng để đảm bảo tính thực tế và độ chính xác). Trong giai đoạn demo, máy tính chạy `FastAPI` + Python ML Core điều phối nhận diện trực tiếp qua Webcam/Camera và WebSocket với độ trễ tối ưu.

> **Quy tắc runtime:** tài khoản mới không nhận bệnh án mẫu; dashboard không suy ra “bình thường” hay 100% khi chưa có dữ liệu. Minimap hiện chạy với sơ đồ test tổng hợp để kiểm tra UI và logic va chạm; muốn dùng trong nhà thật phải nạp sơ đồ đo thực, hiệu chuẩn vị trí và kiểm chứng sai số trên thiết bị.

> Xem trọn bộ 7 sơ đồ chuẩn Mermaid tại `docs/diagrams/`:
> - [01_kien_truc_tong_the.md](./docs/diagrams/01_kien_truc_tong_the.md): Kiến trúc tổng thể toàn hệ thống.
> - [02_smart_sos_sequence.md](./docs/diagrams/02_smart_sos_sequence.md): Luồng xác minh đếm ngược SOS 15–30 giây.
> - [03_distance_estimation_flow.md](./docs/diagrams/03_distance_estimation_flow.md): Ước lượng khoảng cách mét & đối chiếu mốc nhà.
> - [04_training_pipeline.md](./docs/diagrams/04_training_pipeline.md): Quy trình dữ liệu và huấn luyện mô hình.
> - [05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md](./docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md): Kết nối và giao diện Dashboard Người giám hộ.
> - [06_context_brain_state_machine.md](./docs/diagrams/06_context_brain_state_machine.md): Ghi chú thiết kế context brain; hiện là phác thảo, chưa khớp runtime.
>
> Xem chi tiết dữ liệu huấn luyện & nguồn dataset uy tín tại:
> - [03_du_lieu_va_nguon_train_data.md](./docs/03_du_lieu_va_nguon_train_data.md)
>
> **Phạm vi demo dự kiến 30/11/2026:** Tài liệu phạm vi này được lập cho buổi demo đã lên kế hoạch; cần kiểm tra lại luồng thực sự chạy được trước khi tái sử dụng. Lifestyle/PyOD là hướng mở rộng, không mặc định là tính năng đã được đánh giá thực tế.

> **Rà soát hồi quy 27/11/2026:** Nhật ký cũ ghi 35/35 ở một số nhóm và 10 pass/1 skip ở nhóm server/geo; file báo cáo được dẫn không có trong checkout hiện tại. Xem số này là kết quả lịch sử, chưa tái kiểm chứng.

> **Kết nối điện thoại:** Tab Camera AI của dashboard hiển thị mã QR để mở `/phone` trên điện thoại cùng mạng Wi-Fi, giảm thao tác nhập địa chỉ thủ công. Ảnh QR tải từ QuickChart; địa chỉ mở thủ công xuất hiện nếu tải QR thất bại.

> **Camera điện thoại qua LAN:** `getUserMedia` cần secure context (HTTPS hoặc localhost trên chính thiết bị). URL LAN dùng HTTP có thể bị chặn; kiểm tra trên trình duyệt đích.

> **Mode & vị trí:** Phone chỉ chạy mode tự động và gửi `SET_MODE: auto` khi WebSocket kết nối. GPS dùng `watchPosition` tự động sau khi người dùng cấp quyền, gửi lại tọa độ mới nhất khi socket reconnect. Geolocation trên web cũng cần HTTPS/localhost. Dùng `tools/start_phone_tunnel.ps1` để mở URL HTTPS tạm qua `tools/cloudflared.exe`; script hỏi xác nhận `PUBLIC`, tự dừng tunnel bằng Ctrl+C và cảnh báo Quick Tunnel công khai ứng dụng cho bất kỳ ai có URL.

> **Minimap nhà trên camera:** Dashboard phủ sơ đồ JSON gồm kích thước nhà, các đoạn tường liền/đứt và chấm vị trí khởi đầu. Bước chân cùng hướng điện thoại đẩy chấm, kiểm tra va chạm với tường và phát cảnh báo; camera/YOLO xử lý vật trong ảnh riêng. Map test là tọa độ tổng hợp nhưng chạy đúng logic như map thật. Vị trí chỉ ước lượng từ bước chân nên sai số tích lũy; cần hiệu chuẩn và đo thử thiết bị trước khi dùng thực tế. Preview camera được giới hạn nhịp và bỏ frame cũ khi kênh bận.

Sơ đồ có thể nạp từ JSON hoặc biểu mẫu CSV trên tab Camera AI, gồm tường và nội thất hình chữ nhật/tròn. Marker quay theo hướng điện thoại; đã bỏ nút thử hướng. Sơ đồ lớn cuộn theo marker với chuyển động mượt. Nét đứt có thể đánh dấu cửa/lối mở `collidable: false`. Dashboard PC chỉ hiện cảnh báo bằng hình/chữ; âm thanh hướng dẫn ở điện thoại.

## 2. Đặc tả Các Phân hệ Chức năng Cốt lõi & Bộ não Điều phối

> **Dashboard caregiver:** Giao diện demo có các thành phần trạng thái cảnh báo, kết nối và camera. Mức độ cập nhật và nguồn dữ liệu cần được kiểm tra trên phiên chạy cụ thể; nhãn giao diện không tự chứng minh thiết bị đang gửi dữ liệu thật.

| Phân hệ | Đầu vào (Input) | Logic xử lý & Đầu ra (Output) |
| :--- | :--- | :--- |
| **1. Định hướng, Định vị mốc, Đo khoảng cách & Cảnh báo** | Camera + map JSON; voice tùy luồng | Code có thành phần nhận diện, ước lượng độ sâu và tham chiếu map. Sai số khoảng cách/định vị và cảnh báo cần được đo trên thiết bị, môi trường thực tế trước khi khẳng định. |
| **2. Thuốc (OCR và phân loại ảnh)** | Ảnh hộp/vỉ/đơn thuốc | Có thành phần OCR và phân loại bao bì. Không khẳng định đầy đủ tên/liều/HSD hoặc an toàn dùng thuốc nếu chưa xác minh kết quả; xử lý API ngoài tùy cấu hình. |
| **3. Nhận diện tiền VNĐ** | Ảnh tờ tiền | Có logic phân loại và cộng tổng; khả năng kiểm chứng OCR và độ chính xác cần đối chiếu triển khai hiện tại và đánh giá trên dữ liệu độc lập. |
| **4. Điều phối ngữ cảnh & TTS** | Camera, lệnh và trạng thái hệ thống | Coordinator có các trạng thái và mức ưu tiên âm thanh; hành vi thời gian thực cần kiểm tra theo cấu hình chạy. |
| **5. Smart SOS & xác minh khẩn cấp** | Từ khóa, nút hoặc tín hiệu theo cấu hình | Mô tả luồng dự kiến. Không mặc định đã tích hợp đủ đếm ngược, còi, đọc hồ sơ y tế và gửi thông báo trên mọi đường kích hoạt. |
| **6. Theo dõi Lối sống bên ngoài (Lifestyle Tracking)** *(Nhánh mở rộng)* | Dữ liệu sinh hoạt CSV 14–30 ngày + Cảm biến gia tốc điện thoại | `StepCounter` đếm bước/km lọc rung tay & phát hiện ngã; `LifestyleMonitor` + `PyOD` (IForest/LOF) học không giám sát phát hiện bất thường sinh hoạt dài hạn. *(Giữ mã nguồn, hoãn khỏi kịch bản demo 30/11).* |

## 3. Danh sách 6 Repo GitHub Core Đạt Chuẩn (Active + Permissive License)

Chi tiết đánh giá & file `README.md` gốc xem tại [REVIEW_TONG_HOP_CORE_REPOS.md](./docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md):

| Repository GitHub | Stars / Giấy phép | Vai trò làm nền/bàn đạp |
| :--- | :--- | :--- |
| `fastapi/fastapi` | 104.9k \| **MIT** | Backend Python REST & WebSocket kết nối Camera, Dashboard Người giám hộ & Pipeline AI (`code/api/server.py`). |
| `PaddlePaddle/PaddleOCR` | 92.9k \| **Apache-2.0** | Đọc hộp thuốc, đơn thuốc tiếng Việt & chữ số tiền VNĐ (`code/medicine_ocr/ocr_engine.py`). |
| `google-ai-edge/mediapipe` | 37.7k \| **Apache-2.0** | Nhận diện đồ vật, định vị vật cản Trái/Giữa/Phải & mốc phòng (`code/map_vision/drift_detector.py`). |
| `DepthAnything/Depth-Anything-V2` | 9.1k \| **Apache-2.0** | Đo khoảng cách mét vùng lõi vật cản trong nhà (`code/map_vision/depth_estimator.py`). |
| `SYSTRAN/faster-whisper` | 26.8k \| **MIT** | Nhận diện giọng nói tiếng Việt (STT) & bắt lệnh SOS offline (`code/voice_io/stt_engine.py`). |
| `yzhao062/pyod` | 10.0k \| **BSD-2-Clause** | Mô hình học không giám sát phân tích bất thường lối sống (`code/lifestyle_tracker/activity_monitor.py`). |
Ngày 2026-11-30 đã dọn dataset và checkpoint train gộp thử nghiệm để giải phóng dung lượng. Pipeline hiện dùng lại hai model tiền và thuốc cũ.

Android phải mở `/phone` qua HTTPS tunnel; QR bị ẩn khi Dashboard mở bằng localhost/HTTP để tránh quét URL không dùng được trên điện thoại. SOS backend có bộ đếm tự leo thang, log/ACK va chạm, và kênh SMTP tùy chọn với trạng thái gửi riêng. Webhook mẫu không còn trỏ vào route POST chưa tồn tại.


> **Mobile:** Web Speech API báo xanh dương khi chờ, xanh lá khi ghi nhận hoặc xử lý tiếng nói. Bộ đếm bước trên điện thoại lọc độ lớn gia tốc gồm trọng lực và xác nhận ba đỉnh có nhịp; cần đo thực tế để hiệu chỉnh và đánh giá sai số.

> **Dashboard:** Bốn tab gồm Tổng quan (cảnh báo), Thuốc & Y tế, Camera AI (cấu hình sơ đồ thu gọn), Hồ sơ & Cài đặt (mục Chẩn đoán hệ thống chứa log WebSocket).

> **Tổng quan:** Ưu tiên trạng thái theo dõi, bước chân ước tính, kết nối camera và thuốc; danh sách cảnh báo giới hạn chiều cao và cuộn. Không suy ra sinh hoạt bình thường chỉ từ dữ liệu bước chân.

> **Tìm vật tiếng Việt:** chia trạng thái chưa thấy / chưa chắc / nhận diện ổn định, xác nhận hai khung cùng mục tiêu, giữ ghim tối đa hai giây khi mất dấu và hạn chế lời nhắc lặp. Không tự kết luận đã đến vật từ khoảng cách chưa hiệu chuẩn; cần thử nghiệm trên thiết bị thật và cùng người dùng.

## Xác thực caregiver và giới hạn đầu vào (2026-12-01)

- Một household caregiver dùng chung trạng thái trên dashboard và điện thoại. Tài khoản đầu tiên được tạo qua bootstrap; sau đó đăng ký công khai bị khóa. Trang `/phone` yêu cầu đăng nhập bằng cùng tài khoản.
- API dữ liệu và AI cùng WebSocket cảm biến/camera kiểm tra session caregiver. WebSocket chỉ nhận kết nối same-origin; request API giới hạn body, ảnh có giới hạn byte/pixel, còn cảm biến giới hạn kích thước message, tần suất và biên gia tốc.
- Timestamp cảm biến phía client không điều khiển cửa sổ đếm bước/ngã; backend dùng thời điểm nhận mẫu. SOS bật cờ khẩn cấp không chờ khóa inference và worker bỏ kết quả hoàn tất sau khi SOS bắt đầu.
- Đây vẫn là prototype demo; không dùng dữ liệu y tế thật hoặc công khai Quick Tunnel cho dịch vụ production.
