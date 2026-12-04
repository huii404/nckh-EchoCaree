# Prompt triển khai mở rộng dashboard EchoCare

> Tài liệu prompt lịch sử; các dòng về tính năng chưa có phản ánh thời điểm viết, không phải hiện trạng. Xem [tài liệu hiện hành](../../README.md).

Bộ prompt này hướng dẫn AI lập trình mở rộng repository hiện tại theo các phần nhỏ, không sinh lại dự án. Đọc `docs/README.md` để biết chức năng hiện tại và `quy_tac_lam_viec.md` để biết quy trình dự án.

## Bối cảnh code hiện tại

- FastAPI: `app/main.py`; cấu hình: `app/config.py`; SQLite và hồ sơ: `app/care_store.py`.
- Dashboard tĩnh: `web/index.html`, `web/styles.css`, `web/app.js`.
- Hồ sơ hiện có tên/ngày sinh/thị lực/ghi chú bệnh sử tự do; guardian có tên/email/điện thoại; lịch thuốc, check-in và nhật ký hiện có.
- Chưa có thẻ thời tiết, hồ sơ bệnh nhân dạng chi tiết, danh bạ dịch vụ y tế, tìm cơ sở theo chuyên khoa, dữ liệu bước chân hoặc thiết bị đeo.
- Camera/mic/voice là trải nghiệm cho người khiếm thị; dashboard dành cho người giám hộ, không yêu cầu người đeo camera thao tác bằng mắt/tay.

## Nguyên tắc chung

- Đọc code/test và `git diff` trước khi sửa; giữ nguyên thay đổi không liên quan.
- Dùng migration SQLite tương thích dữ liệu cũ, cách ly dữ liệu theo `account_id`, xác thực mọi API chăm sóc.
- Không lộ secrets ở client, git, log hoặc response. Dữ liệu định danh/vị trí/sức khỏe chỉ dùng đúng mục đích và có thao tác/consent phù hợp.
- Không tạo dữ liệu giả để trình bày như dữ liệu thật. Provider lỗi/chưa cấu hình phải có empty/error state rõ ràng.
- Tính năng y tế là hỗ trợ tra cứu và tổ chức thông tin; không chẩn đoán, kê toa, đổi liều hoặc tự gọi cấp cứu.
- Cập nhật README/docs và changelog theo `quy_tac_lam_viec.md`; chạy các kiểm tra phù hợp và báo cáo trung thực.

---

# Prompt 0 — Khảo sát và thiết kế

```text
Khảo sát repository EchoCare trước khi sửa code. Đọc README.md, quy_tac_lam_viec.md, docs/README.md, app/main.py, app/config.py, app/care_store.py, web/index.html, web/styles.css, web/app.js và test liên quan.

Yêu cầu đích gồm:
1. Thẻ thời tiết thật ở Tổng quan dashboard.
2. Hồ sơ sức khỏe người được chăm sóc chi tiết, có cấu trúc hơn.
3. Tab “Dịch vụ y tế”: danh bạ số nhanh, dropdown chọn bệnh/nhu cầu/chuyên khoa và tra cứu cơ sở theo khu vực.
4. (Tùy chọn, giai đoạn sau) AI tổng hợp thông tin thành nhận định tham khảo, không chẩn đoán.

Chỉ trả về kế hoạch, chưa sửa file:
- sơ đồ luồng hiện tại và điểm tích hợp phù hợp;
- schema/API/UI dự kiến, migration bảo toàn database cũ, quyền theo account_id;
- các trường hồ sơ bệnh nhân nên có, phân biệt dữ liệu gia đình nhập và nhân viên y tế xác nhận;
- lựa chọn nguồn API thời tiết và dữ liệu cơ sở y tế/bản đồ, sau khi kiểm tra tài liệu chính thức, phủ sóng Việt Nam, terms, quota/chi phí và quyền riêng tư. Không bịa provider/endpoint nếu không kiểm chứng được;
- quy trình fallback nhập thủ công khi provider không khả dụng;
- rủi ro dữ liệu nhạy cảm và kế hoạch kiểm tra;
- chia các phần triển khai theo Prompt 1-4.

Mặc định privacy-first: chọn tỉnh/thành thủ công, không lấy GPS nền; chưa bật gửi dữ liệu cho AI; không chia sẻ hồ sơ khi mở bản đồ/gọi điện. Nêu rõ repository hiện không có dữ liệu bước chân/sinh hiệu tự động. Tuân thủ các nguyên tắc trong docs/promt_web/README.md.
```

# Prompt 1 — Tích hợp API thời tiết vào dashboard

```text
Triển khai thẻ thời tiết trên Tổng quan theo thiết kế Prompt 0. Đọc lại code và git diff trước khi sửa.

- Chọn provider đã được kiểm tra tài liệu chính thức; triển khai adapter ở backend, frontend chỉ gọi API cùng origin.
- Cho phép người giám hộ chọn tỉnh/thành hoặc nhập vị trí; chỉ dùng GPS sau thao tác rõ ràng và không lưu tọa độ chính xác lâu dài nếu không cần.
- Hiển thị địa điểm, nhiệt độ/điều kiện hiện tại, dự báo ngắn hạn nếu API có, thời điểm cập nhật, loading/empty/error và nhãn dữ liệu cũ khi dùng cache.
- API key chỉ ở backend qua env; timeout, cache, validate dữ liệu, xử lý quota/lỗi; không giả mạo dữ liệu. Thẻ vẫn hoạt động khi chưa cấu hình provider.
- Không đưa thời tiết vào nhật ký y tế tự động; nó chỉ là ngữ cảnh cho dashboard và lời nhắc phòng ngừa.
- Cập nhật `.env.example`, tài liệu, README changelog. Chạy kiểm tra provider adapter, cache, auth, preference location và lỗi API; báo rõ nếu không thể xác minh live.
```

# Prompt 2 — Mở rộng hồ sơ bệnh nhân

```text
Mở rộng hồ sơ sức khỏe người được chăm sóc trên dashboard; không làm thay đổi luồng camera/mic.

Trước khi code, kiểm tra schema CareStore/migration, API profile, form hiện tại và test. Thiết kế các nhóm dữ liệu có thể thêm/sửa/xóa:
- bệnh nền/tình trạng theo dõi (tên, ngày ghi nhận, trạng thái, ghi chú, nguồn ghi nhận);
- dị ứng (tác nhân, phản ứng, mức độ, ghi chú);
- thuốc đang dùng và thông tin đơn do gia đình ghi lại (tên, hoạt chất tùy biết, liều theo toa, cách dùng, giờ, ngày bắt đầu/kết thúc, người kê/ghi chú); không tự đề xuất liều;
- tiền sử phẫu thuật/nhập viện;
- bác sĩ/cơ sở đang theo dõi, số liên hệ;
- chỉ số sức khỏe nếu người chăm sóc nhập (loại, giá trị, đơn vị, ngày giờ, người ghi), tuyệt đối không tự tạo số đo;
- triệu chứng/check-in theo ngày do gia đình ghi nhận.

Yêu cầu kỹ thuật:
- Migration SQLite tương thích DB cũ và giữ nguyên medical_notes cũ; API xác thực, validate, giới hạn dung lượng và account_id ownership.
- UI chia nhóm rõ ràng, dùng trường bắt buộc tối thiểu, ngày giờ/đơn vị rõ, nhãn “gia đình ghi nhận” và tùy chọn nguồn xác nhận chuyên môn; có xem/sửa/xóa.
- Không gọi đây là bệnh án điện tử đạt chuẩn bệnh viện. Không ghi dữ liệu nhạy cảm vào log. Thiết kế xóa dữ liệu và backup theo phạm vi hiện tại.
- Cập nhật README/docs, changelog; chạy kiểm tra migration, CRUD, account isolation, validation và giao diện liên quan.
```

# Prompt 3 — Tab dịch vụ y tế, liên hệ nhanh và cơ sở phù hợp

```text
Triển khai tab riêng “Dịch vụ y tế” trên dashboard cho người giám hộ.

Phần danh bạ:
- Cho phép gia đình tự nhập/sửa/xóa liên hệ khẩn cấp: tên dịch vụ/người liên hệ, loại (cấp cứu, bệnh viện, bác sĩ, người thân), số điện thoại, ghi chú, khu vực và giờ hoạt động nếu biết.
- Có thao tác gọi điện rõ ràng từ thiết bị hỗ trợ tel link; không tự gọi, gửi SMS, email hoặc chia sẻ hồ sơ.
- Số cấp cứu phải theo khu vực và hiển thị nguồn/xác nhận; không hard-code một số dùng toàn cầu nếu chưa xác minh quốc gia.

Phần tìm cơ sở:
- Dropdown “Nhu cầu/chuyên khoa” (ví dụ tim mạch, hô hấp, mắt, nội tiết, cấp cứu) chỉ dùng làm bộ lọc dịch vụ, không phải chẩn đoán.
- Chọn khu vực bằng tỉnh/thành, quận/huyện; GPS chỉ khi người chăm sóc bấm cho phép. Tra cứu từ provider cơ sở y tế/bản đồ đã kiểm tra tài liệu/điều khoản.
- Hiển thị cơ sở, chuyên khoa/dịch vụ liên quan, địa chỉ, số điện thoại, giờ hoạt động nếu nguồn có, khoảng cách chỉ khi có vị trí chính xác được cấp phép, nguồn và thời gian cập nhật.
- Nút mở đường dẫn bản đồ bên ngoài. Không gửi bệnh sử, thuốc hoặc thông tin nhận dạng bệnh nhân tới bản đồ/provider.
- Nếu không có API hoặc không có kết quả, cho phép tra cứu thủ công/danh bạ đã lưu; không bịa cơ sở hay mức độ phù hợp.
- Không dùng quy tắc suy luận bệnh để quyết định bệnh viện nào chữa được bệnh. Kết quả là cơ sở có dịch vụ/chuyên khoa khớp dữ liệu nguồn; người dùng tự xác nhận với cơ sở.
- Tình huống nguy cấp phải nhắc liên hệ dịch vụ cấp cứu địa phương đã được gia đình xác nhận; không chờ tìm kiếm, không tự động gọi.

Dùng adapter backend, secrets env, timeout/rate limit, auth và per-account storage. Cập nhật docs/changelog; kiểm tra CRUD danh bạ, lọc chuyên khoa/khu vực, provider lỗi và không rò hồ sơ bệnh nhân.
```

# Prompt 4 — (Tùy chọn) Nhận định AI tham khảo

```text
Chỉ thực hiện sau khi thời tiết và hồ sơ cấu trúc đã ổn định. Thêm chức năng người giám hộ bấm yêu cầu AI tổng hợp “Nhận định sức khỏe tham khảo”.

- Provider AI gọi ở backend qua adapter, endpoint theo tài liệu chính thức, key ở env. Mặc định tắt nếu chưa cấu hình và chưa có consent riêng.
- Trước khi gửi dữ liệu sức khỏe, thông báo provider nhận dữ liệu gì; bỏ tên/email/điện thoại/tọa độ và chỉ gửi dữ liệu tối thiểu có liên quan. Không log prompt/response; timeout, rate limit, chi phí/quota guard.
- Không chạy liên tục khi refresh. Kết quả tạm thời, không lưu mặc định; nếu lưu cần consent, thời hạn, xem/xóa.
- Đầu ra có cấu trúc gồm dữ kiện, yếu tố có thể liên quan, điểm chưa chắc, gợi ý chăm sóc an toàn, khi nào liên hệ chuyên môn và nguồn. Kiểm tra schema/độ dài, coi ghi chú người dùng là dữ liệu không đáng tin để chống prompt injection.
- Không chẩn đoán, kê thuốc/đổi liều, tạo phần trăm nguy cơ hoặc nguồn bịa. Không đủ dữ kiện thì nói chưa đủ. Không thay hướng dẫn cấp cứu.
- Giao diện tách dữ kiện gia đình ghi nhận khỏi nội dung AI. Nêu rõ AI không phải bác sĩ/chẩn đoán.
- Cập nhật docs/env/changelog; kiểm tra no-consent, data minimization, malformed output, timeout, rate-limit và privacy.
```

# Prompt 5 — Rà soát bàn giao

```text
Review diff triển khai Prompt 1-3 (và Prompt 4 nếu có) như reviewer độc lập. Kiểm tra migration DB cũ, auth/account isolation, secrets/logs, lỗi/quota provider, consent AI, xóa dữ liệu, giao diện responsive, keyboard, voice/camera hồi quy, docs và changelog. Sửa lỗi cụ thể, chạy test/kiểm tra phù hợp và báo cáo theo các mục: Đã kiểm tra; Đã sửa; Kết quả; Giới hạn/chưa xác minh. Không tuyên bố sản phẩm đạt chuẩn y tế hoặc đã được kiểm định lâm sàng.
```

## Quyết định còn cần chốt trước triển khai

- Provider thời tiết và cách chọn vị trí.
- Nguồn API cơ sở y tế/bản đồ; điều khoản, độ phủ và chi phí tại Việt Nam.
- Nhóm bệnh/chuyên khoa trong dropdown; đây là nhu cầu tìm dịch vụ, không phải kết luận chẩn đoán.
- Có/không bật AI bên ngoài, provider và quy trình consent.
- Có lưu lịch sử nhận định hay chỉ tạo theo yêu cầu.
