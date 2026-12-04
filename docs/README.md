# Tài liệu EchoCare

Xem [README chính](../README.md) để tra nhanh các tính năng đang có, cách chạy và cấu hình SMTP, camera, mic, model hoặc SQLite.

Tài liệu này mô tả các chức năng đang có trong repository, cách chúng hoạt động và kế hoạch mở rộng dashboard. EchoCare hiện là prototype chạy cục bộ, hướng tới người khiếm thị/người cao tuổi và người thân chăm sóc. Dashboard chủ yếu phục vụ người giám hộ; người đeo camera tương tác bằng camera, mic và giọng nói.

> **Trạng thái:** Mục “Đang có” phản ánh mã nguồn hiện tại. Thẻ thời tiết, hồ sơ sức khỏe chi tiết và tab dịch vụ y tế đã được triển khai trong prototype; nguồn dự báo và danh bạ dịch vụ vẫn có giới hạn như ghi bên dưới. Cảnh báo cảm biến, nhận diện vật và thông tin sức khỏe chưa được kiểm định như thiết bị y tế hoặc thiết bị hỗ trợ đi lại an toàn.

## Chức năng đang có

### 1. Camera AI và nhận diện vật thể

- Sau khi đăng nhập, ứng dụng tự yêu cầu mở camera; người dùng cần cấp quyền trình duyệt. Có nút thủ công để bật lại nếu quyền bị từ chối.
- Ảnh preview được thu nhỏ, gửi định kỳ qua HTTP tới backend FastAPI; YOLO chạy trên máy chủ cục bộ, kết quả được vẽ trên preview.
- Hình camera không được đưa vào nhật ký chăm sóc hay lưu trữ theo luồng thông thường.
- Model chỉ nhận diện nhãn đã huấn luyện; chất lượng phụ thuộc model/phần cứng. Đây chưa phải hệ thống định vị an toàn.
- Có thể bật ước lượng depth tương đối monocular bằng Depth Anything V2 Small qua `ECHOCARE_DEPTH_ENABLED`; backend lấy median depth trong vùng giữa box và gán `near/medium/far` so với các detection cùng frame. Tính năng mặc định tắt, chạy thưa frame và không làm giảm mức cảnh báo bbox hiện có.
- Depth monocular không cho khoảng cách mét đáng tin cậy trong cấu hình này; không suy luận hướng đi hay độ an toàn từ nhãn gần/vừa/xa. Thiếu thư viện/checkpoint thì YOLO vẫn hoạt động và depth báo unavailable.

### 2. Tìm đồ bằng giọng nói

Hướng dẫn quét camera dùng `walking.state` và `walking.fresh` từ API frame. Hệ thống so ảnh với khung trước và ảnh mốc để phát hiện chuyển động tích lũy. Ba khung depth mới phải cho cùng kết luận. Lời tiếp tục còn yêu cầu vùng giữa có độ sâu biến thiên đều như sàn. Voice ghi nhận khi âm thanh bắt đầu và cảnh báo khẩn có thể ngắt lời đang phát. Xem mục Hướng dẫn khi quét camera trong README chính.

- Trình duyệt nhận dạng tiếng Việt và gửi câu lệnh tới bộ phân loại intent.
- Lệnh tìm đồ được đối chiếu với nhãn YOLO; tracker giữ ID vật thể ngắn hạn và hệ thống đọc vị trí tương đối trái/giữa/phải trong khung hình. Camera đổi phiên sẽ xóa frame trước đó để tránh dùng kết quả cũ.
- Nếu chưa thấy vật, người dùng được nhắc quét camera từ từ. Khi thấy, ứng dụng đọc kết quả và kết thúc lượt tìm tương ứng; hệ thống không suy ra khoảng cách thật từ kích thước vật trong ảnh.

### 3. Đọc tin, điều khiển media bằng voice

- Mic có thể nhận lệnh sau khi đăng nhập dù camera chưa mở. Lệnh tìm đồ vẫn cần camera.
- Báo chọn bài rồi phát giọng đọc. Khi đọc xong, trình duyệt gửi mã xác nhận để backend ghi lịch sử. Nhạc và radio xác nhận ngay khi nguồn bắt đầu phát. Mã xác nhận gắn với tài khoản và dùng một lần.

- Một điểm vào lệnh giọng nói phân luồng tìm vật, đọc tin RSS, tin tiếp theo/đọc bài chi tiết, phát nhạc/radio và dừng.
- Tin tức được lấy từ RSS, cache ngắn hạn; bài chi tiết chỉ lấy từ miền báo được cho phép.
- Nguồn nhạc và radio phụ thuộc dịch vụ/nguồn cấu hình và mạng. Khi đang phát âm thanh, mic có thể tạm dừng; có thể dừng bằng phím Escape.
- Không đảm bảo mic có thể nghe lệnh dừng khi trình duyệt đang phát audio hoặc ở chế độ nền.

### 4. Tài khoản, hồ sơ người được chăm sóc và dashboard

- Tài khoản người giám hộ cục bộ, mật khẩu băm và phiên đăng nhập cookie HttpOnly.
- Dashboard có tổng quan (kèm thẻ thời tiết), hồ sơ/chăm sóc, dịch vụ y tế, nhật ký và trang Camera AI.
- Hồ sơ có tên/ngày sinh, tình trạng thị lực, ghi chú bệnh sử cũ và các mục có cấu trúc cho bệnh nền, dị ứng, phẫu thuật/nhập viện. Người giám hộ có tên, email và điện thoại.
- Dữ liệu hồ sơ lưu trong SQLite cục bộ. Phiên bản hiện tại hướng tới một gia đình trên một máy, chưa phải dịch vụ đa hộ gia đình triển khai Internet.

### 5. Lịch thuốc và ghi nhận chăm sóc

- Trang đang mở kiểm tra các lịch đã đến giờ trong ngày và phát lần lượt khi voice rảnh. Chỉ ghi “đã nhắc” khi lời đọc bắt đầu. Xác nhận đã uống là bước riêng.

- Người giám hộ thêm thuốc, liều theo ghi chú và giờ nhắc.
- Ứng dụng nhắc trên dashboard/trình duyệt khi trang đang mở; người nhà/người dùng xác nhận đã uống hoặc bỏ qua.
- Có ghi chú sức khỏe và nhật ký sự kiện chăm sóc.
- Đây không phải hồ sơ bệnh án chuẩn bệnh viện, không thay thế đơn thuốc hoặc tư vấn chuyên môn.

### 6. Thời tiết và Dịch vụ y tế (mới)

- Thẻ thời tiết lấy vị trí ước tính từ trình duyệt khi mở trang và khi bấm Làm mới; nếu trình duyệt cung cấp sai số, thẻ hiển thị sai số. API địa điểm lưu trước đây vẫn tồn tại nhưng thẻ hiện tại không dùng địa điểm đã lưu.

- Khi vào dashboard, trình duyệt xin quyền vị trí hiện tại; tọa độ chỉ truyền tới backend để truy vấn dự báo, không lưu SQLite. Dashboard hiển thị điều kiện hiện tại và dự báo 3 ngày qua backend, cache 15 phút. API key không cần cho prototype phi thương mại; attribution Open-Meteo hiển thị trên thẻ.
- Tab Dịch vụ y tế lưu danh bạ do gia đình nhập; tra cứu cơ sở gần vị trí qua Overpass/OpenStreetMap và cung cấp link tìm theo chuyên khoa/khu vực. EchoCare không tự xác minh chất lượng bệnh viện hoặc gửi hồ sơ bệnh nhân sang bản đồ.
- Danh bạ dùng số do gia đình nhập; cần xác nhận số cấp cứu theo địa phương. Link gọi chỉ mở sau khi người dùng bấm.

### 7. Hồ sơ sức khỏe chi tiết

- Các mục bệnh nền/tình trạng, dị ứng và tiền sử phẫu thuật/nhập viện lưu tách bảng, có thêm/xóa và cách ly theo tài khoản. Form hiển thị dữ kiện do gia đình ghi nhận.
- Bệnh sử cũ dạng văn bản được giữ nguyên. Chưa triển khai thuốc với trường hoạt chất/người kê, chỉ số sinh hiệu hay hồ sơ tài liệu đính kèm.

### 8. Cảm biến chuyển động và cảnh báo

- Backend có API nhận gia tốc từ nguồn tích hợp bên ngoài và có thể gửi email khi vượt ngưỡng. Giao diện hiện không thu dữ liệu gia tốc tự động: nút **Kiểm tra gửi email** chỉ gửi sự kiện mô phỏng, không chứng minh có cảm biến đang hoạt động. Email ưu tiên địa chỉ người giám hộ, sau đó đến email tài khoản.
- API có thể nhận tọa độ trong payload để đưa vào email; nút kiểm tra hiện chỉ gửi `simulated: true`.
- Cảnh báo là tín hiệu dựa trên kích thước bbox và vùng giữa ảnh; lời đọc nay mô tả những gì camera thấy, không khẳng định khoảng cách thật hoặc đã xảy ra té ngã/cấp cứu.

### 9. Cấu hình cục bộ và model

- Cấu hình backend qua biến môi trường/`.env`; dữ liệu chăm sóc dùng SQLite.
- Công cụ `tools/promote_model.py` tạo phiên bản model mới có manifest/hash và cập nhật active pointer mà không ghi đè checkpoint gốc.

## API chính hiện có

- `GET /health`
- `/api/v1/auth/*` — đăng ký, đăng nhập, đăng xuất, phiên hiện tại.
- `GET /api/v1/dashboard/snapshot`, `GET /api/v1/events` — trạng thái dashboard và SSE.
- `POST /api/v1/vision/frame`, `POST /api/v1/camera/status` — xử lý ảnh camera và trạng thái camera.
- `POST /api/v1/voice/search`, `POST /api/v1/voice/command`, `POST /api/v1/voice/cancel` — tìm đồ và định tuyến voice.
- `/api/v1/care/profile`, `/api/v1/care/medications*`, `/api/v1/care/notes`, `/api/v1/care/status`, `/api/v1/care/events` — hồ sơ và chăm sóc.
- `/api/v1/care/medical-records*`, `/api/v1/care/medical-contacts*` — hồ sơ sức khỏe cấu trúc và danh bạ y tế.
- `GET /api/v1/weather/current?latitude=...&longitude=...` — dự báo theo vị trí trình duyệt; các API `/api/v1/weather`, `/api/v1/weather/search`, `PUT /api/v1/weather/location` vẫn hỗ trợ vị trí đã lưu.
- `POST /api/v1/care/alerts/acceleration` — cảnh báo gia tốc.
- `GET /api/v1/news/article`, `GET /api/exp/tts` — trích nội dung bài báo và TTS.

## Kế hoạch mở rộng dashboard còn lại

### A. Nâng cấp API thời tiết (đã có bản cơ bản)

Đã có thẻ theo vị trí trình duyệt và dự báo 3 ngày; API tìm và lưu địa điểm tồn tại nhưng giao diện hiện không có bộ chọn. Cần bổ sung stale fallback khi provider lỗi và kiểm tra quota/terms nếu thay đổi phạm vi sử dụng.

Thời tiết có thể cung cấp ngữ cảnh cho lời nhắc phòng ngừa (“trời nóng, cân nhắc chuẩn bị nước”), nhưng không đủ để kết luận bệnh.

### B. Mở rộng hồ sơ sức khỏe/bệnh án gia đình

Đã có bệnh nền, dị ứng và tiền sử phẫu thuật/nhập viện ở dạng cơ bản. Có thể tiếp tục mở rộng:

- bệnh nền/tình trạng đang theo dõi; ngày ghi nhận và trạng thái hiện tại;
- dị ứng (tác nhân, phản ứng, mức độ, ghi chú);
- thuốc đang dùng (tên, hoạt chất nếu biết, liều theo toa, thời điểm, người kê/ghi chú, ngày bắt đầu/kết thúc);
- tiền sử phẫu thuật/nhập viện;
- bác sĩ/cơ sở đang theo dõi và thông tin liên hệ;
- chỉ số do gia đình/chuyên môn nhập (ví dụ huyết áp, đường huyết, thân nhiệt) kèm đơn vị, thời điểm, người ghi nhận; không tạo chỉ số giả;
- triệu chứng/check-in theo thời gian và tệp/giấy tờ chỉ khi có yêu cầu riêng về bảo mật, lưu trữ và xóa.

Phân biệt dữ liệu do gia đình nhập với nội dung do nhân viên y tế xác nhận. Hỗ trợ sửa/xóa, lịch sử cập nhật phù hợp, kiểm soát quyền truy cập theo tài khoản và migration bảo toàn hồ sơ SQLite cũ. Không gọi đây là bệnh án điện tử đạt chuẩn bệnh viện nếu chưa đáp ứng yêu cầu pháp lý/kỹ thuật tương ứng.

### C. Mở rộng tab Dịch vụ y tế

Đã có danh bạ thủ công và tìm kiếm mở trên OpenStreetMap theo chuyên khoa/khu vực. Có thể mở rộng bằng nguồn API cơ sở y tế có dữ liệu chuyên khoa xác thực:

Danh bạ thủ công, dropdown chuyên khoa/khu vực, click-to-call và link bản đồ đã có. Phần còn lại là tích hợp nguồn API y tế xác thực, nếu tìm được nguồn có độ phủ/điều khoản phù hợp; không tự gọi hoặc tự chia sẻ hồ sơ.

Không suy luận rằng một bệnh viện cụ thể phù hợp để điều trị chỉ dựa vào tên bệnh. Bộ lọc phải dựa trên chuyên khoa/dịch vụ và dữ liệu cơ sở có nguồn. Tình huống cấp cứu cần hiển thị hướng dẫn gọi số cấp cứu địa phương đã xác minh, không chờ thuật toán gợi ý bệnh viện.

### D. Nhận định sức khỏe có AI hỗ trợ (tùy chọn)

Có thể bổ sung sau khi dữ liệu hồ sơ và nguồn thời tiết ổn định. AI chỉ tóm tắt yếu tố cần lưu ý từ dữ liệu thực có, thể hiện rõ điểm chưa chắc chắn và gợi ý trao đổi với chuyên môn; không chẩn đoán, kê đơn hoặc tính xác suất lâm sàng chưa được thẩm định. Gửi dữ liệu tới API AI bên ngoài phải có đồng ý riêng, bỏ thông tin định danh và cấu hình bảo vệ dữ liệu.

## Tài liệu triển khai

- [Bộ prompt lịch sử cho dashboard](ban_giao_du_an/promt_web/README.md)
- [Đặc tả Mic, đọc báo và nhạc/radio](VOICE_NEWS_MUSIC_SPEC.md)
- `FEATURE_PROPOSALS.md` từng được tham chiếu nhưng hiện chưa có trong repository; nội dung định hướng hiện được tổng hợp trong tài liệu này.

## Giới hạn và điều kiện trước khi triển khai

- Chọn nhà cung cấp thời tiết, bản đồ/cơ sở y tế và AI bằng cách kiểm tra tài liệu chính thức, điều khoản, độ phủ, quota, chi phí, quyền riêng tư và khả năng hoạt động tại Việt Nam.
- Dữ liệu bước chân, thiết bị đeo và sinh hiệu chưa có trong ứng dụng; chỉ bổ sung khi có nguồn/tích hợp thực.
- Trước khi dùng dữ liệu sức khỏe với AI bên ngoài, cần có consent rõ ràng, tối thiểu hóa dữ liệu, timeout, giới hạn chi phí và cơ chế xóa.
- Prototype chưa được kiểm định lâm sàng, chưa được chứng nhận là thiết bị y tế, và chưa được đánh giá là thiết bị hướng dẫn đi lại an toàn.



Trong giao diện, tên người giám hộ ở nút EC trên thanh bên mở hộp thoại thông tin liên hệ; thông tin này không còn nằm trong biểu mẫu bệnh nhân. Phần lịch chăm sóc/hồ sơ sức khỏe và phần dịch vụ y tế được trình bày thành các card lớn theo từng hàng mục, chọn qua dropdown Nội dung.

## Bàn giao và tài liệu lịch sử

- [Hướng dẫn bàn giao hiện hành](ban_giao_du_an/HUONG_DAN_BAN_GIAO.md) là điểm bắt đầu cho cài đặt, dữ liệu và nghiệm thu.
- `ban_giao_du_an/ban_giao_echocare.pdf` và `review_du_an.md` là bản đánh giá tại thời điểm lập, có thông tin và số kiểm thử đã cũ; không dùng làm đặc tả hiện tại.
- `noi-quy/` chứa thể lệ và biểu mẫu gốc của cuộc thi, không phải tài liệu mô tả tính năng đã điền.
