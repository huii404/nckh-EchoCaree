# Báo cáo sơ bộ: Đánh giá trùng lặp và hướng đổi mới của EchoCaree

> **Phiên bản:** 1.4  
> **Ngày cập nhật:** 23/11/2026  
> **Phạm vi:** Khảo sát sơ bộ sản phẩm công khai, tài liệu và mã nguồn hiện có trong repository.  
> **Lưu ý:** Đây không phải tổng quan học thuật đầy đủ, thẩm định pháp lý/sở hữu trí tuệ hay xác nhận hiệu năng lâm sàng.

## 1. Tóm tắt

EchoCaree là prototype tích hợp nhiều thành phần mã nguồn mở nhằm minh họa các công cụ hỗ trợ người khiếm thị: nhận diện vật cản và khoảng cách, đọc thông tin thuốc, nhận diện tiền VNĐ, theo dõi hoạt động, Smart SOS và dashboard người chăm sóc.

Nhiều tính năng riêng lẻ đã có sản phẩm hoặc nghiên cứu tương tự. Điểm có thể tạo khác biệt không nằm ở việc chỉ gom nhiều mô hình AI, mà ở một quy trình cụ thể được thiết kế và đánh giá tốt cho người dùng Việt Nam. Hướng phù hợp với nguồn lực hiện tại là tập trung vào **đọc thông tin thuốc tiếng Việt có cơ chế yêu cầu xác nhận khi ảnh hoặc kết quả không đủ tin cậy**. Những phân hệ khác có thể giữ vai trò minh họa trong prototype.

Các chỉ số hiện được trình bày trong tài liệu dự án chưa nên xem là hiệu năng đã được chứng minh trên dữ liệu thật. Benchmark runner hiện gán sẵn các giá trị Precision, Recall, F1 và độ trễ cơ sở; mô tả provenance cũng ghi dữ liệu tổng hợp khi không có dữ liệu riêng. Theo thông tin của nhóm, dữ liệu hiện còn giả lập, nhiễu, lỗi hoặc chưa được làm sạch và kiểm tra nhãn đầy đủ. Vì vậy, model có thể hoạt động đúng hoặc sai khó dự đoán trong điều kiện thực tế.

## 2. Bản chất và phạm vi của dự án hiện tại

Dự án nên được mô tả là **prototype tích hợp và điều chỉnh các thư viện/mô hình mã nguồn mở, kết hợp với logic điều phối do nhóm xây dựng**. Nhóm đã thực hiện công việc tích hợp đáng kể để tạo luồng demo phức tạp; tuy nhiên, việc tích hợp một core có sẵn không đồng nghĩa với việc nhóm tự phát triển hoặc huấn luyện toàn bộ mô hình nền.

| Lớp trong dự án | Mô tả phù hợp |
|---|---|
| Core mã nguồn mở | FastAPI, PaddleOCR, MediaPipe, faster-whisper, PyOD, Depth Anything và các thành phần liên quan. |
| Tích hợp của nhóm | Kết nối các module, quy tắc điều phối, cấu hình, API, dashboard và kịch bản demo. |
| Thành phần thử nghiệm | Phân loại thuốc/tiền, phát hiện bất thường, ước lượng độ sâu và các luồng nhận diện đang phụ thuộc chất lượng dữ liệu, trọng số và môi trường chạy. |
| Chưa được chứng minh | Độ chính xác trên tập dữ liệu thực được kiểm soát, độ tin cậy ngoài phòng demo, khả năng sử dụng với người khiếm thị và lợi ích so với ứng dụng hiện có. |

## 3. Mức độ trùng lặp với sản phẩm và nghiên cứu hiện có

| Nhóm chức năng | Mức độ trùng lặp sơ bộ | Ví dụ đối chiếu | Nhận xét |
|---|---|---|---|
| Đọc chữ, tài liệu, nhận diện sản phẩm/tiền và mô tả cảnh | Cao | Seeing AI có các kênh đọc văn bản, tài liệu, sản phẩm và tiền; Google Lookout hỗ trợ tài liệu và nhãn thực phẩm. | Không nên xem nhận diện chữ, mô tả cảnh hoặc tiền nói chung là điểm mới. Cần xác định rõ phạm vi dữ liệu, ngôn ngữ và tình huống riêng. |
| Nhận diện vật cản và hỗ trợ di chuyển | Cao | Các công cụ như STEP Navigation và Orientir hỗ trợ điều hướng trong nhà/ngoài trời hoặc nhận biết vật cản. | Kết hợp camera, âm thanh và rung là hướng đã có. Mức khác biệt phải gắn với kịch bản, dữ liệu hoặc cách đánh giá cụ thể. |
| Hỗ trợ nhìn bằng AI hoặc người trợ giúp | Cao | Be My Eyes kết hợp hỗ trợ trực quan bằng AI và tình nguyện viên; WeWALK cung cấp nền tảng di chuyển và trợ giúp trực quan. | Hỗ trợ từ xa và mô tả hình ảnh không phải điểm mới độc lập. |
| Đọc/nhắc thông tin thuốc cho người khiếm thị | Có nhiều sản phẩm và nghiên cứu gần tương tự | Tổng quan hệ thống về ứng dụng y tế cho người mù/giảm thị lực ghi nhận nhận diện thuốc, đọc hướng dẫn và nhắc liều. | Có thể nghiên cứu chuyên sâu theo nhãn thuốc tiếng Việt và luồng xác nhận, nhưng phải kiểm tra dữ liệu và khảo sát tài liệu sâu hơn trước khi tuyên bố mới. |
| Tổ hợp vật cản + bản đồ nhà + thuốc/OCR + tiền VNĐ | Có thể khác về tổ hợp, chưa đủ căn cứ để khẳng định tính mới | Các sản phẩm công khai thường tập trung vào một số nhóm tác vụ riêng. | Tổ hợp tạo giá trị demo; điểm nhấn thực tế có thể là cấu hình bản đồ căn nhà để bổ sung ngữ cảnh cho vật cản. Tổ hợp tính năng tự nó chưa phải đóng góp khoa học nếu không có bài toán và đánh giá rõ ràng. |

Đã có nghiên cứu Naviblind tại Việt Nam về trợ lý đa phương thức giúp người khiếm thị nhận diện thông tin sản phẩm từ ảnh và giọng nói. Do đó, không nên tuyên bố rộng rằng EchoCaree là “trợ lý AI tiếng Việt đầu tiên” nếu chưa có khảo sát tài liệu toàn diện.

## 4. Đề xuất hướng khác biệt

### Phạm vi demo đã chốt

Demo ngày **30/11/2026** tập trung vào bốn nhóm chức năng và một lớp giao tiếp/cảnh báo dùng chung:

1. **Vật cản:** nhận diện vật thể/vật cản, đọc hướng hoặc khoảng cách theo khả năng chạy thực tế, phát cảnh báo âm thanh/rung nếu phần cứng hỗ trợ.
2. **Bản đồ nhà:** nạp file JSON mô tả kích thước phòng và các mốc cố định để bổ sung ngữ cảnh cho nhận diện vật cản/định vị. Repo đã có `configs/indoor_map_sample.json`, `IndoorLandmarkLocalizer` và logic đọc map tham chiếu. Với phạm vi gấp, “import map” được hiểu là chọn/cấu hình file JSON hợp lệ trước demo; chưa hứa có màn hình upload/chỉnh sửa map cho người dùng nếu giao diện chưa có.
3. **Thuốc và OCR:** chụp/đưa ảnh vào OCR, đọc các trường nhận được (tên, hàm lượng, hạn dùng nếu có); khi ảnh mờ, thiếu trường hoặc kết quả xung đột thì báo cần chụp lại/xác nhận, không khẳng định an toàn thuốc.
4. **Tiền VNĐ:** nhận diện các mệnh giá có trong demo, đọc kết quả và tổng tiền nếu luồng đang chạy ổn định; từ chối/báo không chắc khi CNN và OCR mâu thuẫn.
5. **Voice/cảnh báo hai phía:** giữ lại vì code logic đã có. Phía người dùng nhận hướng dẫn/cảnh báo bằng TTS (và còi trong luồng SOS); phía người giám hộ theo dõi trạng thái/cảnh báo trên dashboard realtime, còn gửi webhook phụ thuộc cấu hình endpoint hoạt động. Đây là lớp xuyên suốt các luồng, không phải phân hệ AI mới cần train.

OCR là công nghệ dùng chung cho luồng thuốc/tiền, không cần tách thành một sản phẩm hay phân hệ mở rộng độc lập. Voice/TTS và thông báo caregiver là lớp giao tiếp/cảnh báo dùng chung. Smart SOS/lifestyle tracker không thuộc trọng tâm đánh giá model lần này, nhưng có thể dùng kịch bản SOS sẵn có để minh họa dashboard và luồng cảnh báo hai phía nếu kiểm thử ổn; phải gắn nhãn dữ liệu demo và không mở rộng logic trong tuần cuối.

Điểm tạo khác biệt khả thi trong thời gian còn lại là **một demo tích hợp có cấu hình map căn nhà và có cách xử lý kết quả không chắc**, thay vì tuyên bố phát minh các core model. Đây là khác biệt ở phạm vi và cách tích hợp, chưa phải tuyên bố tính mới khoa học.

### Đối chiếu sơ đồ với cây mã nguồn: giữ, thu gọn, tạm đưa khỏi demo

Đã dùng lệnh Windows `tree /F /A` trên `code/`, `web_caregiver/`, `configs/` và `docs/diagrams/`, sau đó đối chiếu kết quả với sơ đồ 01–05, các endpoint và UI. Cây thư mục xác nhận dự án có các nhánh `map_vision`, `medicine_ocr`, `vnd_currency`, `voice_io`, `sos_engine`, `lifestyle_tracker`, `context_brain`, `api` và UI caregiver. `tree` cũng liệt kê `__pycache__`; đây là file sinh tự động, không tính là tính năng. Việc module tồn tại trong cây chỉ chứng minh code/tài liệu có mặt, không chứng minh mọi luồng đã tích hợp hoặc chạy tin cậy.

| Nhánh/tính năng hiện thấy trong sơ đồ và cây repo | Quyết định cho demo 30/11 | Lý do và cách xử lý |
|---|---|---|
| Nhận diện vật cản, hướng/khoảng cách, cảnh báo âm thanh/rung | **Giữ trọng tâm** | Nằm trực tiếp trong `code/map_vision/` và luồng camera. Chỉ demo các nhãn/kịch bản đã chạy được. |
| Map nhà, kích thước phòng và mốc cố định | **Giữ, thu gọn** | Có `configs/indoor_map_sample.json`, localizer và map drift detector. Demo dùng map cấu hình sẵn; Excel→JSON là tùy chọn nếu kịp, chưa có trong app. |
| Thuốc và OCR | **Giữ trọng tâm** | Có `medicine_ocr`, endpoint ảnh/OCR và UI kết quả. Giới hạn ở đọc trường nhìn thấy được và báo cần xác minh khi không chắc. |
| Tiền VNĐ và OCR đối chiếu | **Giữ trọng tâm** | Có module `vnd_currency` và endpoint nhận dạng. Không khẳng định chính xác nếu nhận dạng/OCR mâu thuẫn. |
| Voice/TTS cho người dùng | **Giữ như lớp giao tiếp** | Có `voice_io/tts_engine.py`; dùng lời nhắc ngắn cho vật cản, thuốc/tiền và trạng thái SOS nếu luồng tương ứng chạy. Không cần coi STT là một tính năng demo riêng. |
| SOS xác minh và cảnh báo caregiver | **Giữ bản demo giới hạn** | Có `sos_engine`, backend, banner và WebSocket dashboard. Demo bằng nút/kịch bản có kiểm soát; webhook bên ngoài chỉ trình bày là gửi được khi endpoint cấu hình hoạt động. |
| Đếm bước, km, giờ ngủ/thức, bất động, PyOD phát hiện bất thường | **Tạm đưa khỏi phạm vi demo** | `lifestyle_tracker/`, biểu đồ tab Lifestyle, API `/api/v1/lifestyle/log` và cảm biến điện thoại tạo thành nhánh riêng, không cần để trình diễn 4 tác vụ đã chốt. Không xóa code trong tuần demo. |
| Kích hoạt SOS từ bất thường lối sống/quá giờ thức | **Loại khỏi sơ đồ demo** | Phụ thuộc nhánh Lifestyle bị hoãn; giữ trigger thủ công/giọng nói hoặc kịch bản SOS đã xác nhận. |
| Phone sensor page và luồng cảm biến cho bước chân/té ngã | **Tạm hoãn, trừ kịch bản test SOS đã ổn định** | `web_caregiver/phone_sensor.html` cùng `/ws/sensors` hiện gắn với đếm bước và phát hiện ngã. Không đưa thành yêu cầu bắt buộc của demo vật cản/thuốc/tiền/map. |
| External Vision API fallback | **Không dùng làm đường chính** | Phụ thuộc khóa mạng và dịch vụ ngoài; chỉ là fallback tùy cấu hình. Chuẩn bị ca từ chối/retry hoặc ảnh demo dự phòng. |
| Dashboard lối sống/KPI ngủ dậy | **Ẩn hoặc đánh dấu “ngoài phạm vi demo” nếu kịp** | Giữ dashboard caregiver tối giản quanh cảnh báo/SOS, thuốc, camera và dữ liệu demo/live; không xóa endpoint/module nền. |

**Không xóa các thư mục/code bị hoãn ở thời điểm này.** “Loại bỏ” trong kế hoạch có nghĩa là loại khỏi luồng demo, sơ đồ kiến trúc demo, mô tả tính năng trọng tâm và checklist kiểm thử. Xóa module thật có thể làm gãy import, test, UI hoặc luồng SOS, đồng thời không cần thiết để đạt mốc 30/11.

### Cách lọc tính năng và tài liệu

Đánh giá từng mục theo bốn câu hỏi, theo thứ tự:

1. **Có phục vụ trực tiếp kịch bản demo đã chốt không?** Nếu không, đưa khỏi phạm vi trình diễn.
2. **Có đường đi end-to-end trong repo không?** Kiểm tra UI/input → endpoint/pipeline → output/voice/dashboard; chỉ thấy tên module hoặc sơ đồ thì chưa đủ.
3. **Dữ liệu, model, thiết bị và cấu hình có sẵn, chạy lặp lại được không?** Nếu phụ thuộc data giả/bẩn, API ngoài, phần cứng chưa chắc hoặc cần train dài, giảm xuống demo tùy chọn/backlog.
4. **Có thể đóng băng trước 28/11 và diễn tập ổn định không?** Nếu cần sửa lớn sau ngày 27/11, không đưa thành cam kết demo.

Tài liệu nên lọc theo cùng tiêu chí, không xóa lịch sử:

- `README.md`: thêm khung “Phạm vi demo 30/11”, sửa trạng thái đầu trang thành prototype tích hợp và tách module còn trong repo nhưng chưa trình diễn khỏi kết quả kiểm thử model ngoài thực tế.
- `y_tuong_vide_coding_chi_tiet.md`: tách tính năng demo hiện tại và hướng mở rộng (Lifestyle/PyOD, cảm biến điện thoại, STT nâng cao).
- `plan.md`: đánh dấu các nhiệm vụ Lifestyle/PyOD, dữ liệu cảm biến và mở rộng SOS là hoãn sau demo; giữ các việc thuộc vật cản/map, thuốc/OCR, tiền và cảnh báo caregiver trong checklist đến 27/11.
- `docs/diagrams/01_kien_truc_tong_the.md`: giữ làm sơ đồ kiến trúc toàn dự án/backlog; dùng sơ đồ demo mới để thuyết trình.
- `docs/diagrams/06_pham_vi_demo_30_11.md`: sơ đồ mới chỉ thể hiện luồng chính demo và khoanh riêng Lifestyle/PyOD, phone sensor, external API là ngoài phạm vi.
- `docs/diagrams/02_smart_sos_sequence.md`: chỉ giữ nhánh trigger SOS được demo; bỏ khỏi bản demo trigger dựa vào bất thường Lifestyle/quá giờ thức và cam kết gọi điện nếu code chưa thực hiện.
- `docs/diagrams/04_training_pipeline.md`: đánh dấu nhánh Lifestyle/PyOD ngoài train/demo hiện tại; ghi rõ dữ liệu synthetic/thử nghiệm và không coi số liệu gán sẵn là đánh giá thật.
- `docs/diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md`: cập nhật tab caregiver/cảnh báo thật với UI, không mô tả nội dung tab/thông tin chưa hiển thị.
- `docs/04_giao_thuc_cam_bien_dien_thoai.md`, `web_caregiver/phone_sensor.html` và các phần Lifestyle trong `docs/03_du_lieu_va_nguon_train_data.md`: chuyển nhãn thành “mở rộng/ngoài demo 30/11”, không xóa vì vẫn có thể dùng sau demo.
- `docs/evaluation_summary.md` và `docs/evaluation_summary.json`: chỉ đưa vào phụ lục/tham khảo với nhãn dữ liệu synthetic/demo; không trình bày như kết quả đánh giá model thật cho demo.
- `docs/repo_reviews/`: giữ làm tài liệu nguồn về core/license, không đưa danh sách repo vào phần tính năng người dùng hoặc tuyên bố đó là sản phẩm nhóm tự phát triển.

Sơ đồ mới cho buổi demo được đặt tại `docs/diagrams/06_pham_vi_demo_30_11.md`. Sơ đồ thể hiện các luồng giữ lại và khoanh riêng nhánh bị hoãn; nó không thay thế sơ đồ kiến trúc toàn repository.

### Logic phụ nên bổ sung cho các luồng chính

Các mục dưới đây là **logic hỗ trợ/độ tin cậy**, không phải phân hệ AI hoặc tính năng sản phẩm độc lập. Chỉ chọn phần giúp luồng hiện có an toàn, dễ hiểu hoặc dễ khôi phục hơn.

| Logic phụ | Luồng chính được hỗ trợ | Hiện trạng trong repo | Đề xuất / ưu tiên |
|---|---|---|---|
| **Email caregiver cho cảnh báo mức nghiêm trọng** | Backend ghi cảnh báo → dashboard caregiver | Dashboard được broadcast qua WebSocket; `CaregiverNotifier` hiện POST HTTP webhook trong luồng SOS escalation. Chưa thấy gửi email/SMTP. | Thêm email như một kênh phụ cho **SOS đã leo thang** và cảnh báo thuốc mức nghiêm trọng đã xác nhận. Chỉ gửi khi cấu hình SMTP/provider và người nhận hợp lệ; bất đồng bộ, retry giới hạn và ghi trạng thái gửi/lỗi. Đây là ưu tiên nếu thông tin cấu hình sẵn sàng trước 27/11; nếu không thì ghi backlog, không chặn demo. |
| **Chính sách mức độ và kênh cảnh báo** | Camera/OCR/SOS → TTS + dashboard + email/webhook | Một số nhánh tự tạo alert; chưa có bộ phân phối chung cho mọi mức độ. | Thống nhất `INFO/WARNING/CRITICAL`: thông tin thường chỉ vào dashboard; cảnh báo vừa dùng dashboard/TTS; nghiêm trọng dùng dashboard/TTS và gửi caregiver; email chỉ ở sự kiện nghiêm trọng. |
| **Chống gửi lặp (dedupe/cooldown)** | Vật cản liên tục, OCR quét lại, SOS retry | TTS đã có cooldown/khử lặp câu giống nhau 3 giây; chưa thấy quy tắc chung cho email/alert events. | Tạo mã sự kiện theo loại + nguồn + cửa sổ thời gian; gộp cảnh báo cùng nguyên nhân và chỉ gửi một email cho một đợt sự cố. Đặc biệt không gửi email cho mỗi camera frame. |
| **Xác nhận đã nhận cảnh báo** | Caregiver nhận SOS/email | Dashboard có nút “An toàn” và “Leo thang” khi SOS đang xác minh; chưa có xác nhận email độc lập. | Ghi người/thời điểm caregiver thao tác, trạng thái đã xác nhận và lịch sử chuyển trạng thái. Email chỉ là thông báo; nút xác nhận trong dashboard/backend mới là trạng thái xử lý chính thức. |
| **Trạng thái gửi theo từng kênh** | Alert delivery | Webhook notifier đã ghi `delivered`, HTTP status, lỗi và số lần thử trong bộ nhớ; UI không có trạng thái email vì kênh chưa tồn tại. | Theo dõi riêng `dashboard/ws`, `webhook`, `email`; không dùng một cờ “đã gửi” chung. Khi email/webhook lỗi, dashboard vẫn lưu cảnh báo và thể hiện rõ lỗi gửi. |
| **Kiểm tra chất lượng ảnh và từ chối có hướng dẫn** | Vật cản, thuốc/OCR, tiền | Một số luồng đã trả trạng thái ảnh lỗi/cần xác minh; hành vi khác nhau theo endpoint. | Chuẩn hóa phản hồi ảnh mờ/trống, OCR thiếu trường, CNN/OCR mâu thuẫn: nói ngắn gọn cần chụp lại/đưa vật vào giữa khung, không đoán kết quả. |
| **Kiểm tra map trước khi nạp** | Map nhà → vật cản/định vị | Localizer đọc JSON; chưa thấy wizard/map uploader. | Kiểm tra schema, đơn vị mét, kích thước dương, nhãn hợp lệ và tọa độ mốc trong biên phòng. Báo lỗi cụ thể trước khi chạy; map sai không được âm thầm coi là map hợp lệ. |
| **Nguồn và độ mới dữ liệu trên dashboard** | Dashboard caregiver | Có nhãn demo/live và trạng thái kết nối backend; nhãn này chưa nhất thiết chứng minh điện thoại/camera vẫn đang gửi dữ liệu mới. | Tách trạng thái backend khỏi “lần cuối nhận dữ liệu thiết bị/camera”; cảnh báo khi dữ liệu cũ hoặc mất stream để caregiver không hiểu nhầm kết nối server là thiết bị vẫn online. |
| **Chế độ diễn tập an toàn** | SOS/email/demo caregiver | Có các nút giả lập trên tab Nhật ký & Demo. | Gắn `is_demo`/`source` vào sự kiện từ đầu đến mọi kênh. Khi test, chặn gửi email thật hoặc thêm tiền tố `[DEMO]` và chỉ cho gửi tới địa chỉ thử nghiệm. |
| **Giảm dữ liệu nhạy cảm trong thông báo** | Email/webhook hồ sơ y tế | SOS webhook hiện có thể kèm GPS, danh sách liên hệ và tóm tắt y tế. | Email mặc định chỉ nên báo loại sự cố, thời gian, trạng thái và đường dẫn/mở dashboard; không đính ảnh, không gửi toàn bộ bệnh án/đơn thuốc. Chỉ gửi chi tiết cần thiết khi người dùng đã đồng ý và kênh được bảo vệ. |

#### Luồng email đề xuất

1. Backend tạo sự kiện đã chuẩn hóa với `event_id`, loại, mức độ, thời gian, nguồn và cờ `is_demo`.
2. Cập nhật trạng thái caregiver dashboard/WebSocket như hiện nay.
3. Bộ phân phối chính sách quyết định sự kiện có cần email không; chỉ sự kiện CRITICAL đã xác nhận/leo thang mới đủ điều kiện.
4. Gửi email trong worker/thread nền với timeout và số lần retry giới hạn để không chặn API, nhận diện camera hay TTS.
5. Lưu trạng thái riêng `pending/sent/failed`, provider response và thời điểm thử; dedupe bằng `event_id` để tránh gửi lặp.
6. Nếu gửi thất bại, giữ alert trên dashboard, ghi lỗi và không báo “đã gửi email”. Không coi SMTP chấp nhận thư là bằng chứng người nhận đã đọc.

**Giới hạn demo:** repository hiện chưa có SMTP settings hoặc mailer. Nếu muốn làm trước 30/11, cần có tài khoản gửi thử, SMTP/provider, địa chỉ nhận thử và biến môi trường giữ bí mật; tuyệt đối không ghi mật khẩu/email cá nhân thật vào repo. Chỉ làm trước ngày đóng băng 27/11, thử bằng inbox test, xác nhận email không lặp và dashboard vẫn hoạt động khi SMTP offline. Nếu không có cấu hình thật, mô phỏng trạng thái gửi trong demo và ghi rõ là giả lập, không tuyên bố email đã được gửi thật.

#### Thứ tự làm trong thời gian còn lại

- **Ưu tiên cho demo:** chuẩn hóa mức độ, chống lặp, ghi nguồn/dữ liệu demo, trạng thái mất kết nối và lỗi ảnh/map; đây là logic nhỏ, hỗ trợ trực tiếp các luồng đã chốt.
- **Email:** làm nếu có SMTP/provider và người nhận test sẵn; chỉ email SOS escalation/cảnh báo nghiêm trọng, có dedupe, retry giới hạn và test offline trước 27/11.
- **Sau demo:** xác nhận email độc lập, nhiều người nhận/ưu tiên, hàng đợi bền vững và retry dài hạn.

Không mở rộng checklist 28–29/11: hai ngày này chỉ diễn tập các logic đã đóng băng.

## 5. Đánh giá dữ liệu và mô hình

Theo xác nhận của nhóm, dữ liệu và data train hiện ở mức dữ liệu giả, dữ liệu bẩn và dữ liệu lỗi. Chất lượng này khiến kết quả mô hình khó dự đoán. Đây là giới hạn quan trọng cần công khai và là lý do để xem các kết quả hiện tại như thử nghiệm kỹ thuật.

Trong mã nguồn `code/evaluation/run_benchmarks.py`, các giá trị Precision/Recall/F1 được gán cố định trong hàm benchmark; độ trễ có cộng phần đo một phép tính nhỏ thay vì đo đầy đủ suy luận của các model. Khi không có dữ liệu riêng, phần provenance ghi rõ synthetic benchmark/demo suites. Do đó:

- Các con số trong `docs/evaluation_summary.md` hiện không nên trình bày như kết quả kiểm thử mô hình trên tập dữ liệu thật.
- Việc có trọng số trong `models/` chứng minh có artifact model, nhưng không tự chứng minh cách tạo dữ liệu, quy trình train, chất lượng nhãn hoặc hiệu năng tổng quát.
- Test tự động đạt không đồng nghĩa model chính xác với ảnh/âm thanh ngoài thực tế; nhiều test kiểm tra logic, hợp đồng dữ liệu và nhánh mock/fallback.
- Cần phân biệt rõ **kiểm thử phần mềm**, **benchmark mô phỏng**, **đánh giá model trên dữ liệu giữ lại**, và **thử nghiệm khả dụng với người dùng**.

### Quy trình dữ liệu tối thiểu cho demo

1. Đóng băng phạm vi và danh sách lớp/trường cho vật cản, thuốc/OCR và tiền; xác định trước câu TTS/cảnh báo caregiver cho kết quả an toàn, cần chú ý và không chắc. Không thêm lớp mới sau ngày chốt train.
2. Dùng bảng tính làm giao diện nhập liệu map cho người mới: một sheet **Phòng** (tên, chiều rộng, chiều dài, đơn vị), một sheet **Mốc cố định** (label, tọa độ X, tọa độ Y, ghi chú) và tùy chọn sheet **Vật thể di động**. Cung cấp file mẫu có nhãn cột, ví dụ/hướng dẫn và ô đơn vị rõ ràng.
3. Với demo 30/11, đường an toàn nhất là điền Excel mẫu rồi chuyển/xuất sang đúng JSON schema mà code hiện tại đọc (`room_size_m`, `static_landmarks`, `movable_objects`). Chưa thấy luồng import Excel trong code; chỉ triển khai bộ chuyển Excel→JSON nếu thư viện và thời gian cho phép, rồi kiểm tra JSON đầu ra. Nếu không, chuẩn bị JSON đã chuyển sẵn để nạp bằng cấu hình.
4. Kiểm tra map JSON: định dạng, kích thước dương, tọa độ mốc nằm trong phạm vi hợp lý, nhãn khớp với object detector. Giữ một file map mẫu đã xác thực để dự phòng.
5. Làm sạch tập ảnh demo: loại file hỏng/trùng, sửa nhãn sai rõ ràng, phân biệt ảnh dùng chỉnh model với ảnh giữ riêng để kiểm tra.
6. Ghi số mẫu, nguồn và hạn chế từng bộ; không trộn ảnh tổng hợp với ảnh thật mà không ghi nhãn provenance.
7. Đánh giá theo từng tác vụ: vật cản (đúng lớp/hướng/cảnh báo), thuốc (đúng từng trường OCR và tỷ lệ cần xác nhận), tiền (đúng mệnh giá và tỷ lệ xung đột/từ chối), voice/cảnh báo (nghe rõ, đúng ưu tiên, dashboard nhận được trạng thái).
8. Tạo bộ kịch bản demo gồm cả ảnh tốt, ảnh khó và trường hợp từ chối; chuẩn bị kết quả dự phòng đã ghi hình/chụp nếu thiết bị hoặc model không chạy.
9. Không dùng benchmark hiện tại làm số liệu thật nếu chưa thay phần gán chỉ số cố định bằng đo lường trên mẫu đã ghi nhận.

### Map thân thiện với người mới

Đề xuất trải nghiệm dài hạn là **mẫu Excel có nhãn cột rõ ràng → kiểm tra dữ liệu → xuất JSON chuẩn → nạp map vào hệ thống**. Cách này giúp người dùng điền chiều rộng/chiều dài phòng và vị trí các mốc mà không phải tự viết cú pháp JSON. Nên thêm danh sách label hợp lệ, đơn vị mét, ví dụ tọa độ gốc và cảnh báo khi tọa độ ngoài kích thước phòng.

Trong code hiện có, map được đọc từ JSON bởi localizer/drift detector; chưa tìm thấy import Excel hay giao diện chỉnh map. Vì vậy, với mốc demo, hãy dùng mẫu Excel như công cụ chuẩn bị và chỉ thêm chuyển đổi tự động nếu hoàn tất trước ngày 27/11. Tránh đưa tính năng upload/biên tập map mới vào hai ngày kiểm thử cuối.

### Dashboard caregiver: logic tạo cảm giác an tâm

Đọc `web_caregiver/index.html`, `web_caregiver/app.js` và `code/api/server.py` cho thấy dashboard hiện đã có nền tảng phù hợp để minh họa an toàn:

- Trạng thái kết nối backend và cờ dữ liệu demo/live.
- Banner SOS nổi bật, đồng hồ xác minh và thao tác **“Leo thang” / “An toàn”**.
- Nhật ký cảnh báo, lịch sử quét thuốc, thông tin thuốc cần xác minh và hồ sơ/liên hệ khẩn cấp.
- Vị trí GPS gần nhất, log sự kiện, WebSocket caregiver cập nhật snapshot.
- Tab camera AI có chế độ vật cản/khoảng cách, thuốc và tiền; cho phép webcam hoặc tải ảnh.

Để người giám hộ cảm thấy an tâm, khi demo cần làm rõ bốn điều: **điều gì vừa xảy ra, lúc nào, hệ thống đã làm gì, người giám hộ cần làm gì tiếp**. Cảnh báo cần mức độ dễ phân biệt, nội dung ngắn, thời gian gần nhất và nguồn (cảm biến/giọng nói/quét ảnh/demo). Khi đang xác minh, nút xác nhận an toàn và leo thang phải dễ nhìn; khi mất kết nối hoặc dữ liệu là demo, badge cần nói rõ. Đây là khuyến nghị về cách trình bày và diễn tập, không mặc định dashboard hiện đã đáp ứng hết các điểm này.

## 6. Kế hoạch đến demo 30/11/2026

Kế hoạch giả định bắt đầu từ **23/11/2026**, có bảy ngày chuẩn bị từ 23 đến 29/11, trong đó **28–29/11 là hai ngày kiểm thử cuối**. Ngày **30/11** là demo. Nếu nhóm đã hoàn thành một phần ở các ngày đầu, dùng thời gian đó để giảm rủi ro, không mở rộng phạm vi.

| Ngày | Trọng tâm | Việc cần chốt |
|---|---|---|
| **23/11 (D-7)** | Đóng phạm vi, kiểm kê | Chốt 4 luồng demo: vật cản, map JSON, thuốc/OCR, tiền. Ghi model/dependency nào chạy được trên máy demo; lập danh sách lỗi P0/P1. Đóng băng tính năng mới. |
| **24/11 (D-6)** | Dữ liệu/map | Kiểm tra/làm sạch bộ ảnh nhỏ cho thuốc, OCR và tiền. Hoàn thiện mẫu Excel và map JSON đầu ra đã xác thực; quyết định có kịp làm chuyển Excel→JSON không. Tách mẫu chỉnh với mẫu kiểm tra. |
| **25/11 (D-5)** | Train/điều chỉnh có giới hạn | Chỉ train/fine-tune nếu dữ liệu và pipeline thực sự sẵn sàng. Nếu không, giữ pretrained/core hiện có và tập trung cấu hình ngưỡng, tiền xử lý ảnh, nhãn và luồng từ chối. Kiểm tra TTS và đường cập nhật dashboard/webhook. Lưu bản model ổn định để rollback. |
| **26/11 (D-4)** | Tích hợp demo end-to-end | Chạy từng luồng camera/file ảnh, map, TTS/cảnh báo và caregiver dashboard. Sửa lỗi tích hợp nghiêm trọng; không thêm module mới. |
| **27/11 (D-3)** | Fix bug và đóng băng | Sửa lỗi P0/P1 còn lại, chuẩn bị dữ liệu/máy demo/cáp/mạng, tạo bản release dự phòng. Chốt code và model trước khi bắt đầu hai ngày test-only. |
| **28/11 (D-2)** | Chỉ kiểm thử | Chạy checklist trên đúng máy, camera, ánh sáng và file map; kiểm tra voice phía người dùng, trạng thái cảnh báo phía caregiver và độ rõ của dashboard. Không train, không sửa code/tính năng. Ghi lỗi; dùng bản dự phòng nếu lỗi chặn demo. |
| **29/11 (D-1)** | Chỉ kiểm thử tổng duyệt | Diễn tập toàn bộ kịch bản; kiểm tra Excel/JSON đã chốt, âm thanh/rung, OCR, cảnh báo, caregiver dashboard và reset. Không train, không sửa code/tính năng. Chuẩn bị video/ảnh dự phòng và lời trình bày giới hạn. |
| **30/11** | Demo | Trình bày đúng bốn luồng và nói rõ đây là prototype tích hợp core mã nguồn mở, dữ liệu hiện tại còn giới hạn. Không trình bày số benchmark giả lập như kết quả thực nghiệm thật. |

### Quy tắc giữ lịch

- **Ngày 28–29/11 chỉ test:** không train, không thêm tính năng, không refactor. Nếu phát hiện lỗi, chỉ dùng cấu hình/bản phát hành dự phòng đã chốt hoặc ghi nhận để trình bày giới hạn; tránh thay đổi làm phát sinh lỗi mới.
- Không mở rộng ngoài vật cản + map JSON + thuốc/OCR + tiền VNĐ.
- Ưu tiên demo ổn định và có kịch bản dự phòng hơn việc đạt thêm một chỉ số model.
- Nếu train làm giảm độ ổn định hoặc chưa có dữ liệu sạch, giữ checkpoint đang chạy được; không bắt buộc phải train model mới.
- Chuẩn bị 3–5 mẫu mỗi luồng gồm ca dễ, ca khó và ca cần từ chối; số lượng nhỏ này phục vụ diễn tập, không đủ để tuyên bố hiệu năng tổng quát.

## 7. Cách diễn đạt tính mới và đóng góp

### Câu mô tả đề xuất

> EchoCaree là prototype tích hợp các thư viện và mô hình mã nguồn mở để minh họa một số tác vụ hỗ trợ người khiếm thị: nhận diện vật cản có tham chiếu bản đồ nhà, đọc thông tin thuốc bằng OCR và nhận diện mệnh giá tiền VNĐ, với phản hồi bằng voice/cảnh báo cho người dùng và thông tin trạng thái trên dashboard caregiver. Nhóm tập trung vào tích hợp luồng, cấu hình map và phản hồi khi dữ liệu nhận dạng chưa đủ tin cậy. Dữ liệu hiện còn ở giai đoạn thử nghiệm; hiệu năng trên dữ liệu thực và khả năng sử dụng với người dùng mục tiêu cần được đánh giá thêm.

### Cách nêu đóng góp của nhóm

- Tích hợp các core mã nguồn mở thành các module và luồng demo có thể chạy trong phạm vi môi trường dự án.
- Xây dựng logic điều phối giữa camera, OCR/nhận diện, TTS/cảnh báo và giao diện caregiver.
- Tận dụng file map JSON để đưa kích thước phòng và các mốc nhà vào luồng vật cản/định vị.
- Thiết kế luồng thuốc/OCR và tiền có trạng thái cần xác nhận khi thiếu/không chắc dữ liệu.
- Tổ chức bước đầu cấu trúc dữ liệu và kịch bản đánh giá; chất lượng dữ liệu và tính hợp lệ của benchmark còn là công việc tiếp theo.

Không nên ghi rằng nhóm tự phát triển toàn bộ các backbone/model mã nguồn mở, đã đạt độ chính xác 100% trong điều kiện thực, hoặc đã chứng minh tính an toàn/y khoa nếu chưa có đánh giá tương ứng.

## 8. Kết luận

EchoCaree **có trùng lặp ở nhiều tính năng riêng lẻ** và chưa có căn cứ để khẳng định toàn bộ tổ hợp là mới. Với demo 30/11, phạm vi là vật cản có map nhà, thuốc/OCR và tiền VNĐ, với voice cảnh báo người dùng và trạng thái cho người giám hộ qua dashboard. Mẫu Excel→JSON có thể giúp map dễ cấu hình hơn; code hiện có mới đọc JSON, nên chuyển đổi Excel cần được xem là việc tùy chọn theo thời gian. Sự khác biệt nên trình bày ở cách tích hợp, map nhà và luồng cảnh báo hai phía, đồng thời nói rõ đây là prototype dựa trên core mã nguồn mở.

Trong một tuần chuẩn bị, ưu tiên dữ liệu mẫu đủ dùng, ổn định từng luồng và sửa lỗi quan trọng. Hai ngày 28–29/11 được dành riêng cho kiểm thử, không train hay thay đổi code. Nếu dữ liệu chưa đủ sạch để train có ý nghĩa, giữ model/checkpoint hiện có và tập trung hoàn thiện demo có dự phòng.

## 9. Nguồn và cách ghi nguồn ChatGPT

### Nguồn khảo sát sản phẩm/nghiên cứu

- Orientir, [mô tả ứng dụng hỗ trợ di chuyển](https://play.google.com/store/apps/details?id=app.orientir).
- WeWALK, [mô tả ứng dụng điều hướng và trợ giúp trực quan](https://apps.apple.com/vn/app/wewalk-navigation-assistance/id1344297911).
- CTU Journal of Innovation and Sustainable Development, [Naviblind: A multimodal AI assistant…](https://ctujs.ctu.edu.vn/index.php/ctujs/article/view/1898).
- Bài tổng quan hệ thống, [Mobile Health Apps for Individuals Who Are Blind or Have Low Vision](https://pmc.ncbi.nlm.nih.gov/articles/PMC13759188/).
- WHO, [Draft Global Road Map towards Universal Access to Assistive Technology](https://cdn.who.int/media/docs/default-source/assistive-technology-2/global-road-map/260509-roadmap-draft-for-public-review.pdf).

### Nguồn nội bộ dự án

- `README.md`, `y_tuong_vide_coding_chi_tiet.md`, `docs/evaluation_summary.md`.
- `code/evaluation/run_benchmarks.py`.
- `docs/repo_reviews/REVIEW_TONG_HOP_CORE_REPOS.md`.
- `docs/03_du_lieu_va_nguon_train_data.md`, `train_data/README.md`, `train_data/raw/README.md`.
- `docs/diagrams/06_pham_vi_demo_30_11.md` (sơ đồ demo mới).
- `code/medicine_ocr/medicine_checker.py`, `code/vnd_currency/currency_recognizer.py`, `code/context_brain/coordinator.py`.
- `configs/indoor_map_sample.json`, `code/map_vision/localizer.py`, `code/map_vision/drift_detector.py`.
- `web_caregiver/index.html`, `web_caregiver/app.js`, `code/api/server.py`, `code/sos_engine/smart_sos.py`, `code/sos_engine/notifier.py`, `code/voice_io/tts_engine.py`.

### Ghi nguồn nội dung phân tích

> Phần tổng hợp và đề xuất trong báo cáo được soạn với sự hỗ trợ của ChatGPT (OpenAI), theo yêu cầu của nhóm, ngày 23/11/2026. Nhận định dựa trên các tài liệu nội bộ được liệt kê ở trên và các nguồn công khai đã dẫn; nhóm cần kiểm tra lại nguồn, cập nhật khảo sát và tự chịu trách nhiệm về nội dung báo cáo cuối cùng.
