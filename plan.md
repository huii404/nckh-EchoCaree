# KẾ HOẠCH PHÂN LOẠI NHIỆM VỤ DỰ ÁN `nckh-EchoCaree`

> **Bản chất dự án:** Hệ thống **Y tế hỗ trợ cho người khiếm thị** (nhận diện thuốc, tiền VNĐ, vật cản, tìm đồ vật bằng giọng nói, theo dõi vị trí/cảm biến và cảnh báo người giám hộ).  
> **Quy tắc làm việc:** Tuân thủ [quy_tac_lam_viec.md](./quy_tac_lam_viec.md) — tạo nhánh phụ khi làm việc, không push trực tiếp lên `main`, ghi nhận thay đổi vào [docs/CHANGELOG_CODE.md](./docs/CHANGELOG_CODE.md).

---

## 1. Bảng Phân Nhiệm Tổng Quan

| Thành viên | Trọng tâm nhiệm vụ | File báo cáo / Đầu ra bắt buộc | Khu vực phụ trách |
| :--- | :--- | :--- | :--- |
| **Huy Phan** | 1. Test web toàn diện & liệt kê lỗi gửi về cho Đức Huy.<br>2. Đồng bộ UI web: hạn chế icon, hạn chế màu gradient nhiều màu, dùng tone màu trẻ trung. | `markdown_huyphan.md` | `web_caregiver/` (`index.html`, `styles.css`, `app.js`, `phone_client.html`) |
| **Tuấn Anh** | 1. Tổng hợp & đề xuất tính năng y tế hữu ích cho người khiếm thị (đọc `docs/DANH_SACH_TINH_NANG.md` trước để **né tính năng đã có**).<br>2. Nghiên cứu repo GitHub (dùng AI research) tìm các repo hay về **y tế cho người khiếm thị**, ghi lại ý tưởng, link repo và review `README.md`. | `bao_cao_tuananh.md` | `docs/`, nghiên cứu GitHub (`docs/repo_reviews/`) |
| **Đức Huy** | Tự tổng hợp dataset & train lại model Tiền/Thuốc chống ảo giác; tiếp nhận bug từ `markdown_huyphan.md` để sửa; review UI & đề xuất tính năng từ `bao_cao_tuananh.md`. | Sửa lỗi core, tổng hợp dataset & retrain model (`models/`), review PR | `code/`, `train_data/`, `models/`, `configs/` |

---

## 2. Nhiệm Vụ Chi Tiết Từng Thành Viên

### A. Huy Phan — Kiểm thử Web, Báo cáo Lỗi & Đồng bộ UI

#### 1. Test Web & Liệt kê Lỗi (gửi về cho Đức Huy)
- Khởi chạy `tools/start_phone_tunnel.ps1` trên Windows để kiểm thử dashboard và camera điện thoại bằng cùng URL HTTPS (helper tự chạy FastAPI nếu cổng 8000 chưa phục vụ `/phone`):
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\tools\start_phone_tunnel.ps1
  ```
- Nhập `PUBLIC` khi xác nhận Quick Tunnel công khai; nhấn `Ctrl+C` sau khi hoàn tất kiểm thử. Không dùng hồ sơ hoặc dữ liệu thật qua URL tunnel.
- Kiểm tra toàn bộ luồng: đăng ký/đăng nhập, thêm/sửa hồ sơ y tế, nhắc uống thuốc, Smart SOS, luồng camera/telemetry từ điện thoại (`/ws/phone_stream` $\rightarrow$ `/ws/dashboard_feed`), tìm đồ vật bằng giọng nói, tìm cơ sở y tế quanh vị trí GPS.
- Lập file báo cáo **`markdown_huyphan.md`** theo đúng mẫu bảng sau để gửi cho Đức Huy:

```markdown
| STT | Tên lỗi | Mô tả | Đoạn code cho là lỗi | File tên gì? |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Ví dụ: ... | Mô tả hiện tượng & bước tái hiện | `dòng/hàm nghi lỗi` | `web_caregiver/app.js` |
```

#### 2. Đồng bộ UI Web (`web_caregiver/`)
- Rà soát và chỉnh sửa giao diện Dashboard (`index.html`, `styles.css`, `app.js`) và trang điện thoại (`phone_client.html`) để đồng bộ trải nghiệm:
  - **Hạn chế icon** thừa gây rối mắt.
  - **Hạn chế màu gradient nhiều màu**; thay bằng bảng màu phẳng/tối giản, **tone màu trẻ trung**, rõ chữ và dễ nhìn.
  - Đảm bảo bố cục gọn gàng trên cả màn hình máy tính và điện thoại.

---

### B. Tuấn Anh — Đề Xuất Tính Năng Mới & Nghiên Cứu Repo GitHub

> **Lưu ý bắt buộc:** Trước khi đề xuất, đọc kỹ [docs/DANH_SACH_TINH_NANG.md](./docs/DANH_SACH_TINH_NANG.md) để **loại bỏ hoàn toàn các tính năng dự án đã làm rồi**. Đúng trọng tâm **y tế cho người khiếm thị**.

#### 1. Tổng hợp & Đề xuất Tính năng Hữu ích (không trùng cái đã có)
- Lập danh sách trong file **`bao_cao_tuananh.md`** theo đúng form:

```markdown
| STT | Tên tính năng | Mô tả | Bổ sung cho tính năng đang có hay độc lập |
| :-: | :--- | :--- | :--- |
| 1 | Ví dụ: ... | Cơ chế hoạt động & giá trị y tế cho người khiếm thị | Bổ sung cho ... / Độc lập |
```

#### 2. Nghiên cứu Repo GitHub (AI Research) về Y tế cho Người Khiếm Thị
- Sử dụng các công cụ/mô hình AI research để tìm các repo GitHub có tính năng hay, thực tế về **y tế hỗ trợ người khiếm thị**.
- Ghi lại **ý tưởng chính**, **link repo**, và **tóm tắt review `README.md`** (ưu/nhược điểm, khả năng áp dụng, kiểm tra license theo [quy_tac_lam_viec.md](./quy_tac_lam_viec.md)) vào **`bao_cao_tuananh.md`** theo đúng form:

```markdown
| STT | Tên tính năng | Mô tả (Ý tưởng & Review README) | Link repo |
| :-: | :--- | :--- | :--- |
| 1 | Ví dụ: ... | Tóm tắt ý tưởng, điểm hay từ README, license & khả năng tích hợp | https://github.com/... |
```

---

### C. Đức Huy — Dataset, Retrain Model, Sửa Lỗi & Tích Hợp

- **Dataset & Retrain Model:** Tự tổng hợp thêm dataset đa dạng về Tiền VNĐ & Thuốc (Roboflow và nguồn phù hợp, không trùng lặp dữ liệu cũ) để train lại model chống ảo giác nhận diện (`code/vnd_currency/train_currency.py`, `code/medicine_ocr/train_medicine_classifier.py`), kiểm tra bằng `train_data/scripts/validate_datasets.py`.
- **Xử lý Bug & Review UI:** Tiếp nhận `markdown_huyphan.md` để sửa lỗi backend/frontend, review UI đã đồng bộ của Huy Phan.
- **Đánh giá Đề xuất:** Xem xét `bao_cao_tuananh.md` (tính năng mới + repo GitHub tham khảo) để chọn lọc tích hợp vào dự án và chạy kiểm thử hồi quy:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
  ```
