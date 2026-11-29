# Kịch Bản Video Review Dự Án EchoCaree (Tối Đa 7 Phút)

> **Tổng thời lượng dự kiến:** **06:40** (dưới ngưỡng tối đa 07:00 để đảm bảo an toàn khi nộp bài / thuyết trình).  
> **Cấu trúc kết hợp:** **Phần A — Video do AI tạo** (1:25 — minh họa bối cảnh & kiến trúc) + **Phần B — Người quay & Demo thực tế** (5:15 — quay màn hình điện thoại, Dashboard, thừa nhận điểm yếu thực tế và định hướng).  
> **Nguyên tắc nội dung:** Chỉ nêu đúng tính năng đã chạy và số liệu benchmark thực tế có trong repo (`nckh-EchoCaree`).

---

## Tổng Quan Phân Bổ Thời Gian

| Phân đoạn | Thời lượng | Hình thức sản xuất | Nội dung chính |
| :--- | :---: | :--- | :--- |
| **1. Mở đầu & Bài toán thực tế** | `00:00 – 00:45` (45s) | **AI tạo video** | Khó khăn của người khiếm thị trong sinh hoạt hằng ngày |
| **2. Kiến trúc tổng thể EchoCaree** | `00:45 – 01:25` (40s) | **AI tạo video** (Motion graphic) | Luồng 2 chiều: Mobile Web ↔ FastAPI ↔ Vision AI ↔ Caregiver Dashboard |
| **3. Demo Web Mobile & Voice tự động** | `01:25 – 02:50` (1m25s) | **Người quay thực tế** | Mở web là tự nghe (`"Echo ơi"`, `"tìm chai nước"`), lọc ồn, không cần chạm nút |
| **4. Demo Nhận diện Tiền & Thuốc + Benchmark** | `02:50 – 04:10` (1m20s) | **Người quay + Slide số liệu** | Nhận diện tiền VNĐ (YOLOv8n), kiểm tra thuốc 3 lớp (88.33% test), đọc TTS |
| **5. Demo Dashboard Caregiver & Smart SOS** | `04:10 – 05:15` (1m05s) | **Người quay màn hình PC + Phone** | Minimap 2D, bước chân, cảm biến té ngã & xác minh SOS |
| **6. Thừa nhận điểm yếu hiện tại của dự án** | `05:15 – 06:15` (1m00s) | **Người quay trực tiếp** | Thời gian ít & bài toán khó, thiếu dataset chuẩn, tốn thời gian tối ưu/test, hạn chế kỹ thuật |
| **7. Hướng phát triển & Kết luận** | `06:15 – 06:40` (25s) | **Người quay trực tiếp** | Định hướng nghe nhạc, đọc báo tóm tắt AI trên luồng voice tự động |

---

## Chi Tiết Từng Phân Đoạn

### Phân đoạn 1: Mở đầu & Bài toán thực tế (`00:00 – 00:50`) — *AI Tạo Video*
- **Hình ảnh (AI Video):**
  - Cảnh 1 (00:00–00:25): Người khiếm thị đang tìm đồ vật trên bàn, phân biệt tờ tiền khi thanh toán và cầm vỉ thuốc nhưng không biết tên/hạn dùng.
  - Cảnh 2 (00:25–00:50): Chuyển cảnh sang người thân ở xa lo lắng khi người khiếm thị ở nhà một mình. Hiện logo **EchoCaree**.
- **Prompt gợi ý tạo video AI:**
  > *"Cinematic warm realistic video, a visually impaired person in a cozy living room gently touching a table to find a water bottle and medicine blister pack, soft morning sunlight, shallow depth of field, empathetic documentary style, 16:9."*
- **Lời thoại (Voiceover / MC):**
  > *"Với người khiếm thị, những việc tưởng chừng đơn giản như tìm lại chiếc điện thoại, phân biệt tờ 20 nghìn với 500 nghìn, hay kiểm tra đúng hộp thuốc uống mỗi ngày đều tiềm ẩn rất nhiều rủi ro. Và nếu xảy ra té ngã khi ở nhà một mình, người thân khó có thể biết ngay lập tức. Đó là lý do nhóm chúng mình xây dựng **EchoCaree** — hệ thống trợ lý thị giác và giám sát an toàn kết nối trực tiếp giữa điện thoại của người khiếm thị và bảng điều khiển của người chăm sóc."*

---

### Phân đoạn 2: Kiến trúc tổng thể (`00:50 – 01:30`) — *AI Tạo Video (Motion Infographic)*
- **Hình ảnh (AI Motion):**
  - Sơ đồ động 4 khối kết nối bằng luồng sáng: **Web Mobile (Camera + Mic + Cảm biến)** → **FastAPI Server (WebSocket + SQLite)** → **AI Vision (Tiền VNĐ, Thuốc OCR/Classifier, Vật cản)** → **Dashboard Người Chăm Sóc**.
- **Prompt gợi ý tạo video AI:**
  > *"Clean 3D isometric tech animation on dark navy background, glowing teal data streams flowing from a smartphone camera to an AI cloud server node, splitting into object detection, currency recognition, and a caregiver dashboard screen, minimal futuristic style."*
- **Lời thoại:**
  > *"Thay vì bắt người dùng cài app phức tạp, EchoCaree chạy trực tiếp trên trình duyệt di động qua HTTPS. Điện thoại gửi luồng camera, GPS và cảm biến chuyển động theo thời gian thực qua WebSocket về máy chủ FastAPI. Tại đây, các nhánh AI xử lý vật cản, nhận diện tiền, kiểm tra thuốc và gửi phản hồi bằng giọng nói tiếng Việt về lại điện thoại, đồng thời cập nhật trạng thái lên Dashboard cho người thân theo dõi."*

---

### Phân đoạn 3: Demo Web Mobile & Giọng nói tự động (`01:30 – 03:00`) — *Người Quay Thực Tế*
- **Góc quay:** Quay tay cầm điện thoại mở `phone_client.html` (kết hợp screen recording điện thoại ở góc phải khung hình).
- **Thao tác demo:**
  1. Mở trang web trên điện thoại → chỉ vào thanh trạng thái micro tự động chuyển sang màu xanh (`Đang tự động nghe...`) mà **không cần bấm nút tìm kiếm**.
  2. Nói thử một câu hội thoại bình thường (VD: *"Hôm nay trời mát quá"*) → chỉ ra log `[Lọc ồn] Bỏ qua câu ngoài lệnh` (không bị kích hoạt nhầm).
  3. Nói rõ: **"Echo ơi, tìm chai nước"** → hệ thống phản hồi giọng nói *"Bắt đầu tìm chai nước"*, lia camera qua trái/phải để nghe chỉ hướng *"Quay sang trái"*, *"Đi thẳng"* và âm thanh earcon.
  4. Nói **"Hủy tìm kiếm"** để dừng.
- **Lời thoại:**
  > *"Điểm quan trọng nhất nhóm vừa nâng cấp cho người khiếm thị là loại bỏ nút bấm tìm kiếm thụ động. Vì người khiếm thị không nhìn thấy nút để chạm, ngay khi mở web mobile, luồng nhận diện giọng nói tự động sẽ chạy luôn. Để tránh kích hoạt nhầm khi xung quanh có tiếng TV hay người khác nói chuyện, tụi mình tích hợp bộ lọc độ tin cậy, từ khóa đánh thức như 'Echo ơi', 'Trợ lý ơi', và tự động tạm ngắt micro khi máy đang phát giọng nói phản hồi để tránh tự nghe lại tiếng của chính mình. Người dùng chỉ cần nói 'Echo ơi, tìm chai nước' hoặc 'vỉ thuốc ở đâu', camera sẽ quét và chỉ hướng bằng giọng nói cùng độ rung."*

---

### Phân đoạn 4: Demo Nhận diện Tiền & Thuốc + Benchmark (`03:00 – 04:25`) — *Người Quay + Đồ họa Số liệu*
- **Góc quay:** Đặt tờ tiền VNĐ và hộp/vỉ thuốc trước camera điện thoại, chèn bảng số liệu benchmark thực tế lên góc màn hình.
- **Thao tác demo & Số liệu hiển thị:**
  1. Đưa tờ tiền trước camera → điện thoại phát âm báo và đọc mệnh giá + khoảng cách ước lượng.
  2. Chèn biểu đồ từ `docs/nghien_cuu/model_tien/` (YOLOv8n `models/vnd_currency_yolo.pt`: `mAP@50 = 51.13%`, `Recall = 70.89%`, tốc độ offline CPU `24.694 ms/ảnh`).
  3. Đưa hộp/vỉ thuốc trước camera → giới thiệu kiến trúc **Hybrid 3 lớp** (PaddleOCR đọc tên & hạn dùng + `medicine_box_classifier.pth` phân loại 6 nhóm thuốc + Fallback API khi cần).
  4. Chèn 2 biểu đồ thực nghiệm mới chạy ngày 30/11 từ `docs/nghien_cuu/model_thuoc/images/` (`Accuracy = 88.33%`, `Macro F1 = 88.00%` trên tập test 60 ảnh, latency CPU `7.058 ms/ảnh`).
- **Lời thoại:**
  > *"Với nhận diện tiền Việt Nam, tụi mình dùng mô hình YOLOv8 Nano tự huấn luyện cho 9 mệnh giá, đạt Recall 70.89% và mAP50 51.13%, tốc độ xử lý offline khoảng 24.7 ms mỗi ảnh trên CPU. Còn với thuốc, hệ thống kết hợp 3 lớp: OCR đọc chữ và hạn sử dụng, kết hợp mô hình phân loại bao bì nhẹ MobileLiteDW kích thước chỉ 181 KB. Trên tập kiểm định 60 mẫu gồm 6 loại thuốc phổ biến, mô hình đạt độ chính xác 88.33% với thời gian suy luận trung bình chỉ 7 ms trên CPU. Nếu không đọc rõ hạn sử dụng, hệ thống luôn cảnh báo cần xác minh lại chứ không tự kết luận an toàn."*

---

### Phân đoạn 5: Demo Dashboard Caregiver & Smart SOS (`04:25 – 05:35`) — *Quay màn hình PC + Điện thoại*
- **Góc quay:** Chia đôi màn hình: bên trái là Dashboard trên laptop (`index.html`), bên phải là điện thoại.
- **Thao tác demo:**
  1. Lướt nhanh 5 tab trên Dashboard: Tổng quan, Thuốc & Y tế, Camera AI, Nhật ký, Hồ sơ.
  2. Chỉ vào **Camera AI** có **Minimap 2D** hiển thị vị trí tương đối theo bước chân và hướng di chuyển.
  3. Thực hiện test cảm biến va chạm / nút xác minh SOS → thấy cảnh báo xuất hiện trên Dashboard với đếm ngược xác minh trước khi leo thang gửi email/webhook cho người thân.
- **Lời thoại:**
  > *"Ở phía người giám hộ, Dashboard cập nhật liên tục trạng thái thiết bị, số bước chân, vị trí GPS và khung hình Camera AI kèm Minimap 2D trong nhà. Khi cảm biến gia tốc trên điện thoại phát hiện chấn động mạnh nghi té ngã, hệ thống sẽ phát âm thanh cảnh báo và đếm ngược xác minh. Nếu người dùng không hủy trong thời gian chờ, cảnh báo SOS sẽ được đẩy lên Dashboard và gửi thông báo tới liên hệ khẩn cấp."*

---

### Phân đoạn 6: Thừa nhận điểm yếu hiện tại của dự án (`05:15 – 06:15`) — *Người Quay Trực Tiếp*
- **Góc quay:** Quay trực diện người thuyết trình (chèn 3–4 bullet tóm tắt rõ ràng bên cạnh để ban giám khảo/người xem dễ theo dõi).
- **Nội dung nhấn mạnh (4 điểm yếu thực tế):**
  1. **Thời gian làm quá ít trong khi dự án thuộc dạng khó:** Kết hợp cùng lúc nhiều mảng (Thị giác máy tính đa nhánh, Nhận diện giọng nói tự động, Cảm biến di động, WebSocket thời gian thực và Dashboard giám hộ) nên hệ thống hiện mới dừng ở mức prototype.
  2. **Chưa đủ dataset thực tế để model nhận diện thật sự chuẩn:** Dữ liệu tiền và thuốc còn thiếu nhiều bối cảnh đời thực (ánh sáng yếu, mờ do rung tay, góc nghiêng gắt, đa dạng chủng loại hộp/vỉ thuốc ngoài hiệu thuốc), nên độ chính xác ngoài thực địa chưa thể đồng đều như trong phòng thử nghiệm.
  3. **Khả năng tối ưu & kiểm thử chiếm phần lớn thời gian:** Nhóm phải dành rất nhiều công sức để tối ưu FPS stream chống lag, sửa lỗi nhận nhầm khuôn mặt/nền gỗ thành tiền hay vỉ thuốc, lọc ồn micro và debug quyền thiết bị trên Android/iOS — điều này làm tốn thời gian và khiến tiến độ mở rộng các tính năng phụ bị chậm lại.
  4. **Các hạn chế kỹ thuật khác:** Sai số tích lũy khi đếm bước chân trên Minimap 2D (dead reckoning), Web Speech API phụ thuộc vào HTTPS và chính sách từng trình duyệt, và server hiện mới hỗ trợ 1 thiết bị mobile kết nối stream trên mỗi tiến trình.
- **Lời thoại:**
  > *"Bên cạnh những kết quả đạt được, nhóm cũng xin thẳng thắn thừa nhận những điểm yếu hiện tại của EchoCaree. Thứ nhất, quỹ thời gian thực hiện quá ít trong khi đây là một dự án khá khó vì phải ghép đồng thời nhiều mảng từ Vision AI, giọng nói tự động, cảm biến điện thoại đến WebSocket thời gian thực. Thứ hai, tụi mình vẫn chưa có đủ bộ dữ liệu thực tế đa dạng ánh sáng, góc chụp và nhiều loại thuốc ngoài thị trường để mô hình nhận diện thật sự chuẩn trong mọi tình huống. Thứ ba, phần lớn thời gian của nhóm đã dồn vào việc tối ưu độ trễ, chống nhận nhầm nền và kiểm thử đi kiểm thử lại trên thiết bị thật — rất tốn thời gian nên một số tính năng phụ chưa kịp hoàn thiện sâu. Ngoài ra, định vị bước chân trong nhà vẫn còn sai số tích lũy, giọng nói trình duyệt phụ thuộc vào HTTPS và hệ thống hiện mới chạy ổn định cho một điện thoại trên mỗi phiên máy chủ."*

---

### Phân đoạn 7: Hướng phát triển & Kết luận (`06:15 – 06:40`) — *Người Quay Trực Tiếp*
- **Góc quay:** Quay trực diện người thuyết trình + màn hình tổng kết.
- **Lời thoại:**
  > *"Từ nền tảng giọng nói tự động vừa hoàn thiện, bước tiếp theo nhóm sẽ tiếp tục thu thập thêm dữ liệu thực tế, kiểm thử kỹ trên Android/iOS và tích hợp thêm các tiện ích rảnh tay cho người khiếm thị như nghe nhạc hay đọc báo tóm tắt bằng AI. Cảm ơn thầy cô và mọi người đã lắng nghe phần review của nhóm!"*

---

## Checklist Chuẩn Bị Trước Khi Quay
- [ ] Bật server FastAPI + tạo link HTTPS (Quick Tunnel hoặc HTTPS LAN) để điện thoại cấp quyền Camera, Micro và GPS.
- [ ] Chuẩn bị sẵn 1 chai nước, 1–2 tờ tiền VNĐ và 1 hộp/vỉ thuốc trên bàn đủ sáng.
- [ ] Xuất sẵn 2 biểu đồ thuốc (`docs/nghien_cuu/model_thuoc/images/`) và biểu đồ tiền (`docs/nghien_cuu/model_tien/images/`) để chèn overlay khi dựng video.
- [ ] Canh đồng hồ khi thu âm/quay thử để tổng thời lượng nằm trong khoảng **06:00 – 06:40** (luôn nhỏ hơn **07:00**).
