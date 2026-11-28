# Kế hoạch rà soát và hoàn thiện dự án `nckh-EchoCaree`

## Cây thư mục dự án và các trường hợp file nặng

Cây dưới đây dùng ký hiệu giống lệnh `tree` trên Windows. Các mục ghi `(ví dụ)` là vị trí minh họa cho gói chia sẻ, không có nghĩa thư mục đó đã tồn tại hoặc ZIP đã được tạo.

### 1. Cây thư mục chính của dự án

```text
nckh-EchoCaree
├── .gitignore
├── README.md
├── plan.md
├── quy_tac_lam_viec.md
├── code\                         Mã nguồn Python
│   ├── api\                      Backend FastAPI
│   ├── context_brain\            Điều phối ngữ cảnh, tích hợp model
│   ├── map_vision\               Thị giác, vật cản, khoảng cách
│   ├── medicine_ocr\             Nhận diện thuốc và OCR
│   ├── vnd_currency\             Nhận diện tiền VNĐ
│   ├── voice_io\                 Giọng nói / TTS
│   ├── sos_engine\               Luồng SOS
│   └── lifestyle_tracker\        Nhánh mở rộng theo dõi lối sống
├── configs\                      Cấu hình mẫu (không chứa hồ sơ thật)
├── docs\                         Tài liệu và sơ đồ dự án
│   ├── diagrams\
│   └── CHANGELOG_CODE.md
├── models\                       Model/trọng số (file nặng, ngoài Git)
├── tools\                        Script và công cụ; EXE/binary ngoài Git
├── train_data\                   Dataset (thường nặng, ngoài Git)
│   ├── raw\                      Dữ liệu gốc
│   ├── processed\                Dữ liệu đã xử lý
│   └── scripts\                  Script xử lý/kiểm định (được đưa lên Git)
├── web_caregiver\                Dashboard web người chăm sóc
└── runs\                         Kết quả chạy local (không đưa lên Git)
```

### 2. Đóng gói các thư mục/file nặng để gửi riêng

```text
Thư mục dự án nckh-EchoCaree
├── code\                         Mã nguồn                         ──> GitHub
├── docs\                         Tài liệu                         ──> GitHub
├── web_caregiver\                Giao diện                        ──> GitHub
├── configs\                      Cấu hình mẫu                     ──> GitHub
├── models\                       Trọng số .pt/.pth/.onnx/...       ─┐
├── train_data\                   Dataset raw/processed lớn         ├─> Nén các nội dung cần gửi
├── tools\                        EXE/binary lớn (nếu có)            ┘
└── runs\                         Kết quả chạy local                 (thường không chia sẻ)
                                                                      │
                                      (ví dụ) nckh-EchoCaree-assets.zip
                                                                      │
                                                                      └──> Gửi qua kho file nhóm
```

Mã nguồn và hướng dẫn vẫn push lên GitHub. Chỉ đưa vào ZIP những model, dataset hoặc binary cần chia sẻ; không nhất thiết nén toàn bộ `models/`, `train_data/` hay `tools/`. Các script `.py`/`.ps1` cần cho dự án tiếp tục được quản lý bằng Git; chỉ binary nặng trong `tools/` mới thuộc gói gửi riêng.

### 3. Nhận ZIP và khôi phục file vào đúng thư mục dự án

```text
Nhận nckh-EchoCaree-assets.zip
└── Kiểm tra nguồn gửi, phiên bản, nội dung và SHA-256
    ├── Không hợp lệ / không rõ nguồn ──> Dừng, hỏi người gửi
    └── Hợp lệ: giải nén vào thư mục gốc nckh-EchoCaree\
        ├── models\                       Model/trọng số trở lại models\
        ├── train_data\                   Dataset trở lại train_data\
        └── tools\                        EXE/binary trở lại tools\
            └── Kiểm tra đường dẫn; chỉ chạy binary khi đã xác minh nguồn
```

**Quy ước cho nhóm:** `.gitignore` hiện loại ZIP, các định dạng trọng số phổ biến, EXE, dữ liệu `train_data/raw/`, `train_data/processed/` và `runs/` khỏi Git. ZIP nên giữ nguyên đường dẫn tương đối `models/`, `train_data/`, `tools/` để giải nén ngay dưới thư mục gốc dự án. Kèm phiên bản, danh sách file, nguồn/license nếu biết, hướng dẫn và SHA-256. Không đưa secrets, hồ sơ y tế hoặc GPS thật vào ZIP; không chạy EXE không rõ nguồn. Tên ZIP ở trên là ví dụ, nhóm thống nhất nơi lưu rồi ghi link thật khi phát hành.

### Việc cần thống nhất/hoàn tất

- [ ] Nhóm thống nhất dịch vụ/kho lưu trữ ZIP và quyền truy cập cho thành viên.
- [ ] Chốt manifest mẫu đi kèm ZIP (tên, phiên bản, nguồn/license, danh sách file, SHA-256, hướng dẫn cài/giải nén).
- [ ] Kiểm kê model/binary hiện cần cho demo, xác nhận đường dẫn đích và người phụ trách cung cấp.
- [ ] Bổ sung link nhận file và checksum vào tài liệu nhóm/README khi có gói phát hành thật; không ghi link giả hoặc thông tin chưa xác minh.

---

> **Mục tiêu:** Rà soát tính năng, luồng dữ liệu, tài liệu và trải nghiệm demo; phân biệt rõ phần đã triển khai, phần đang mô phỏng và phần chưa kiểm chứng. Đây là kế hoạch công việc, không phải xác nhận rằng các hạng mục đã hoàn thành.
>
> **Nguyên tắc:** Tuân thủ [quy_tac_lam_viec.md](./quy_tac_lam_viec.md), bảo vệ dữ liệu cá nhân, ghi nhận thay đổi theo quy định của nhóm và không tuyên bố độ chính xác hoặc khả năng hoạt động thực tế nếu chưa có minh chứng phù hợp.

## 1. Ưu tiên công việc

### 1.1. Rà soát tính năng và luồng dữ liệu

- [ ] Đối chiếu mã nguồn với [danh sách tính năng](./docs/DANH_SACH_TINH_NANG.md); đánh dấu từng mục là **đã triển khai**, **đang triển khai**, **mô phỏng**, **chưa triển khai** hoặc **chưa kiểm chứng**.
- [ ] Với các mục còn thiếu hoặc đang làm dở, mô tả phần việc cụ thể, phụ thuộc và người phụ trách trước khi triển khai.
- [ ] Kiểm tra các luồng trên web: vị trí GPS, camera/telemetry, bản đồ và trạng thái cảnh báo. Ghi rõ dữ liệu nào đến từ thiết bị hoặc dịch vụ thật, dữ liệu nào là dữ liệu mẫu, cache hay mô phỏng.
- [ ] Chỉ thay thế luồng mô phỏng bằng luồng thời gian thực khi đã xác định được nguồn dữ liệu, quyền truy cập, điều kiện mạng và cách xử lý lỗi. Không gắn nhãn “thời gian thực” nếu chưa kiểm chứng khi chạy.
- [ ] Kiểm tra độ tin cậy của các kết quả nhận diện bằng dữ liệu và quy trình đánh giá phù hợp; ghi rõ giới hạn, không suy diễn độ chính xác từ unit test.
- [ ] Kiểm tra kênh email: xác nhận cấu hình, gửi thử bằng tài khoản và dữ liệu thử nghiệm; hiện trạng trong danh sách tính năng ghi nhận SMTP chưa được triển khai thực tế.
- [ ] Kiểm tra bản đồ có cập nhật vị trí và chấm điểm vị trí hiện tại hay không; phân biệt GPS thực, dữ liệu lưu/cache và dữ liệu giả lập. Ghi lại thiết bị, môi trường và kết quả quan sát.

### 1.2. Tài liệu phục vụ vòng 2 và demo

- [ ] Rà soát tài liệu trong `docs/noi-quy/`, đối chiếu thể lệ và yêu cầu vòng 2; hoàn thiện hồ sơ mô tả dự án, nội dung thuyết minh và bản PDF khi phù hợp.
- [ ] Chuẩn bị nội dung gửi ban giám khảo, bảo đảm nhất quán với phiên bản sản phẩm và kết quả đã kiểm chứng.
- [ ] Tạo bộ câu hỏi và gợi ý trả lời cho phần hỏi đáp demo: vấn đề, đối tượng sử dụng, kiến trúc, dữ liệu, AI, quyền riêng tư, giới hạn, kiểm thử và hướng phát triển.
- [ ] Kiểm tra tính đúng/sai của thông tin kỹ thuật và trích dẫn trong tài liệu; ghi nguồn cho các dữ kiện bên ngoài.
- [ ] Rà soát thuật ngữ và câu chữ trong README cùng các tài liệu liên quan. Loại bỏ thông tin lỗi thời, từ ngữ thiếu chuẩn hoặc chi tiết môi trường cục bộ không cần thiết; giữ lại hướng dẫn chạy local khi nó cần thiết và ghi rõ phạm vi sử dụng.
- [ ] Rà soát nội dung bản quyền/tác giả. Bảo toàn các tài liệu hiện có trong `docs/repo_reviews/`; bổ sung đường dẫn đến tài liệu hoặc mục ghi nhận tác giả phù hợp trong README. Không ghi nhận quyền sở hữu đối với mã nguồn bên thứ ba.
- [ ] Cập nhật README về ý tưởng, phạm vi và các thành phần cốt lõi của dự án theo đúng trạng thái triển khai; phân biệt rõ mã tự phát triển với thư viện hoặc repo tham khảo.

### 1.3. Quy trình dùng AI và kiểm thử

- [ ] Đọc mã nguồn và tài liệu hiện có trước khi đề xuất thay đổi. Soạn các prompt hỗ trợ tạo hoặc cải tiến dự án tại `docs/prompt_code/` (dùng tên thư mục thống nhất, không dấu); chia yêu cầu lớn thành các bước nhỏ, nêu rõ đầu vào, kết quả mong đợi và giới hạn.
- [ ] Tạo hoặc cập nhật kiểm thử cô lập trong `tests/` khi cần tối ưu hay sửa mã. Test phải dùng dữ liệu giả lập/fixture, có hướng dẫn chạy và không làm thay đổi mã sản phẩm ngoài phạm vi cần kiểm tra.
- [ ] Với lỗi tái hiện được bằng benchmark hoặc kiểm thử tự động, lưu bước tái hiện, kết quả và bản sửa trong quy trình kiểm thử; chỉ sửa mã chính khi nguyên nhân đã được xác định.
- [ ] Lỗi phụ thuộc thiết bị, cảm biến, camera, mạng hoặc trải nghiệm sử dụng phải được xác minh khi chạy hệ thống trong điều kiện thực tế. Không kết luận hoặc tự động sửa dựa trên phỏng đoán khi chưa có số liệu và bước tái hiện đáng tin cậy.
- [ ] Không dùng “bendmack.py” làm căn cứ cho đến khi xác định đúng tên, vị trí và mục đích của công cụ. Nếu đây là benchmark của dự án, ghi kết quả và môi trường chạy vào báo cáo kiểm thử tương ứng.

## 2. Phân công và đầu ra

Phân công dưới đây phản ánh vai trò dự kiến trong ghi chú hiện có; khối lượng và phần trăm đóng góp cần được xác nhận dựa trên đầu việc hoàn tất, không xem số liệu ước tính là kết quả đã chốt.

| Thành viên | Vai trò dự kiến | Nhiệm vụ chính | Đầu ra |
| :--- | :--- | :--- | :--- |
| **Đức Huy** | Phụ trách kỹ thuật chính, phát triển full-stack | Rà soát tính năng; phân tích và sửa lỗi đã tái hiện; tích hợp frontend/backend; kiểm tra luồng dữ liệu; tổng hợp tài liệu kỹ thuật và phối hợp hoàn thiện mô hình | Báo cáo rà soát, thay đổi mã nguồn có ghi nhận, cập nhật danh sách tính năng và tài liệu liên quan |
| **Huy Phan** (`huyphan`) | Trưởng nhóm, điều phối | Theo dõi tiến độ; kiểm tra luồng demo và giao diện; tổng hợp vấn đề, phân công xử lý và nghiệm thu đầu ra | Báo cáo kiểm tra web, danh sách lỗi có bước tái hiện, tổng hợp tiến độ |
| **Tuấn Anh** | Tổng hợp tài liệu và hỗ trợ kiểm thử | Kiểm tra tài liệu/nguồn tham khảo; chuẩn bị câu hỏi demo; chạy một số kiểm thử theo phân công và ghi nhận lỗi | Báo cáo tài liệu, bộ câu hỏi demo, báo cáo kiểm thử |

### Cách ghi nhận tiến độ và đóng góp

- [ ] Bổ sung ảnh đại diện của các thành viên (`huyphan`, `tuananh`, `duchuy`) vào tài liệu hoặc trang giới thiệu riêng, sau khi có ảnh được phép sử dụng.
- [ ] Ghi nhiệm vụ, trạng thái, đầu ra và tỷ lệ hoàn thành theo minh chứng trong bảng theo dõi. Không suy ra tỷ lệ đóng góp từ chức danh.
- [ ] Ghi nhận riêng phần việc của Huy Phan và Tuấn Anh dự kiến hoàn tất ngày **28/11/2026**; cập nhật tỷ lệ đóng góp sau khi đối chiếu đầu ra thực tế. Mốc **20%** trong ghi chú ban đầu cần được làm rõ là tỷ lệ chung hay tỷ lệ của từng thành viên trước khi công bố.
- [ ] Ghi nhận mức **70%** dự kiến cho phần việc của Đức Huy chỉ sau khi thống nhất cách tính và đối chiếu khối lượng đã hoàn thành. Các tỷ lệ hiện là số liệu dự kiến, không phải kết quả đánh giá cuối cùng.
- [ ] Tạo README riêng cho phần giới thiệu/ghi nhận đóng góp nếu cần; liên kết từ README chính và bảo đảm thông tin đồng nhất.

## 3. Quy ước cập nhật

- Cập nhật trạng thái từng việc ngay trong tài liệu hoặc bảng theo dõi của nhóm, kèm người phụ trách và minh chứng/đường dẫn đầu ra.
- Trước khi sửa, xem quy tắc làm việc và trạng thái nhánh hiện tại. Ghi các thay đổi tài liệu và mã nguồn vào `docs/CHANGELOG_CODE.md` theo quy định của dự án.
- Khi thay đổi hành vi tính năng, đồng bộ README, [danh sách tính năng](./docs/DANH_SACH_TINH_NANG.md) và tài liệu kỹ thuật liên quan.
- Không ghi thông tin cá nhân, hồ sơ y tế, khóa API hoặc dữ liệu GPS thật vào báo cáo, ảnh demo hay kho mã nguồn.
