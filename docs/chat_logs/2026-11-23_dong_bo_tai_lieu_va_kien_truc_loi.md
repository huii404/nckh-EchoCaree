# Biên bản Trao đổi: Đồng bộ Toàn diện Tài liệu, Sơ đồ Kiến trúc & Đóng băng Phạm vi Demo

- **Thời gian:** 2026-11-23 09:50 (GMT+7)
- **Thành phần:** Đức Huy (Lead ML & Core), Tuấn Anh (Research & Report), Huyphan (Frontend & Scripts), AI Assistant
- **Chủ đề:** Tiếp thu Báo cáo sơ bộ đánh giá trùng lặp & hướng đổi mới, tinh gọn phạm vi demo 30/11, bổ sung kiến trúc Bộ não Ngữ cảnh và chuẩn hóa tài liệu toàn dự án.

---

## 1. Bối cảnh & Tiếp thu Phản biện

Nhóm đã rà soát toàn diện báo cáo độc lập [docs/bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md](../bao_cao_so_bo_danh_gia_tinh_trung_lap_va_huong_doi_moi.md) và thống nhất các kết luận quan trọng:
1. **Thừa nhận đúng bản chất dự án:** EchoCaree là **prototype tích hợp và điều phối các mô hình mã nguồn mở** (FastAPI, PaddleOCR, MediaPipe, Depth-Anything-V2, faster-whisper...), không tự xưng phát minh model nền tảng.
2. **Minh bạch hóa số liệu benchmark:** Bảng chỉ số trong [docs/evaluation_summary.md](../evaluation_summary.md) được làm rõ là kết quả kiểm thử luồng tích hợp mô phỏng nội bộ (`run_benchmarks.py`), chưa phải đánh giá lâm sàng thực tế.
3. **Loại bỏ phát ngôn "bị lố":** Gỡ bỏ các tuyên bố tuyệt đối hóa "100% Accuracy ngoài đời thực" trong các tài liệu trước đây; điều chỉnh về kết quả thực nghiệm trên tập kiểm định nội bộ.
4. **Dọn dẹp tàn dư phiên cũ:** Xóa bỏ hoàn toàn các file nháp tạm thời (`tree.txt`, `note.txt`, `hoi_dap_and_phan_bien.txt`) và loại bỏ Mục 4 về `tree.txt` khỏi [quy_tac_lam_viec.md](../../quy_tac_lam_viec.md).

---

## 2. Các Quyết định Kỹ thuật & Phạm vi Demo 30/11/2026

### A. Chốt cứng 4 luồng trọng tâm Demo
1. **Vật cản gắn với Map nhà:** Nhận diện đồ vật qua MediaPipe, đo khoảng cách vùng lõi bằng Depth-Anything-V2, đối chiếu tọa độ mốc với file cấu hình phòng `configs/indoor_map_sample.json`.
2. **Thuốc & OCR an toàn:** Đọc tên, hàm lượng, hạn dùng bằng PaddleOCR/VietOCR; phân loại bao bì vỉ/hộp quen thuộc bằng MobileLiteDW. Bắt buộc có cơ chế từ chối trả về `NEEDS_VERIFICATION` khi ảnh mờ hoặc thiếu hạn dùng.
3. **Tiền polymer VNĐ:** Phân loại visual qua MobileNetV3 kết hợp kiểm chứng chữ số qua OCR; hỗ trợ tính năng cộng dồn tổng tiền (`sum_notes`).
4. **Lớp phản hồi & giám sát dùng chung:**
   - Người dùng: Nhận hướng dẫn giọng nói TTS qua hàng đợi âm thanh đa mức ưu tiên.
   - Người giám hộ: Giám sát trực quan qua Web Dashboard (Telemetry HUD hiển thị State, FPS, Latency ms).

### B. Thu hẹp & Hoãn các tính năng ngoài trọng tâm
- **Lifestyle Tracking & PyOD 30 ngày:** Giữ nguyên mã nguồn trong `code/lifestyle_tracker/` phục vụ nghiên cứu dài hạn, nhưng hoãn khỏi kịch bản demo 30/11 để tập trung nguồn lực.
- **External Vision API Fallback:** Giữ lại như kênh dự phòng thụ động, không đưa vào luồng demo chính (tránh phụ thuộc vào đường truyền mạng và quota API).

---

## 3. Danh mục Tài liệu & Sơ đồ Đã Cập nhật Đồng bộ

1. **Hệ thống sơ đồ Mermaid (`docs/diagrams/`):**
   - [01_kien_truc_tong_the.md](../diagrams/01_kien_truc_tong_the.md): Bổ sung lớp `Context-Aware Brain State Machine` và `Priority Audio Queue`. Gắn nhãn phân hệ mở rộng cho Lifestyle.
   - [03_distance_estimation_flow.md](../diagrams/03_distance_estimation_flow.md): Bổ sung luồng kết nối `IndoorLandmarkLocalizer` và ngưỡng chuyển trạng thái nguy hiểm `DANGER` ($d < 1.0\text{m}$).
   - [05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md](../diagrams/05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md): Xóa tham chiếu lỗi thời đến `note.txt`, cập nhật Telemetry HUD và badge Live vs Demo.
   - [06_pham_vi_demo_30_11.md](../diagrams/06_pham_vi_demo_30_11.md): Liên kết sơ đồ phạm vi với State Machine.
   - **Tạo mới [07_context_brain_state_machine.md](../diagrams/07_context_brain_state_machine.md):** Trực quan hóa máy trạng thái 6 pha (`IDLE`, `GUIDANCE`, `MEDICINE`, `MONEY`, `DANGER`, `EMERGENCY_SOS`) và 3 mức ưu tiên âm thanh (`EMERGENCY` > `OBSTACLE` > `INFO`) kèm cơ chế ngắt lời tức thì (Preemption).

2. **Tài liệu Kỹ thuật & Kế hoạch:**
   - [y_tuong_vide_coding_chi_tiet.md](../../y_tuong_vide_coding_chi_tiet.md): Cập nhật Phân hệ 6 (Bộ não Điều phối Ngữ cảnh), nhấn mạnh cơ chế an toàn từ chối và trọn bộ 7 sơ đồ.
   - [plan.md](../../plan.md): Tích chọn các nhiệm vụ đã hoàn thành, cập nhật lộ trình 7 ngày tuần cuối (D-7 đến D-0) trước buổi demo 30/11/2026.
   - [docs/evaluation_summary.md](../evaluation_summary.md): Bổ sung hộp cảnh báo Disclaimer về nguồn gốc chỉ số mô phỏng kỹ thuật.
   - [train_data/README.md](../../train_data/README.md) & [train_data/raw/README.md](../../train_data/raw/README.md): Đồng bộ đầy đủ 6 thư mục con thô và phân định rõ ràng giữa phần cần train vs không cần train.

---

## 4. Kế hoạch Tuần Cuối (D-7 đến Demo 30/11)

- **23/11 (D-7):** Đóng băng phạm vi, hoàn tất đồng bộ tài liệu và sơ đồ.
- **24/11 (D-6):** Chuẩn bị tập ảnh demo (ảnh nét, ảnh mờ, ảnh lỗi) và file map phòng demo.
- **25/11 (D-5):** Cân chỉnh ngưỡng và kiểm tra độ trễ.
- **26/11 (D-4):** Tích hợp end-to-end với webcam và loa ngoài.
- **27/11 (D-3):** Đóng băng mã nguồn (Code Freeze).
- **28–29/11 (D-2, D-1):** **TEST-ONLY** và tổng duyệt kịch bản demo (không sửa code).
- **30/11:** Demo chính thức.
