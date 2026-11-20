# Biên bản Trao đổi User & AI — Ngày 2026-11-20

## Chủ đề
Chuyển hướng phân hệ theo dõi sức khỏe sang **Theo dõi Lối sống bên ngoài (Web–App)**, thiết lập **Quy tắc làm việc**, dọn dẹp tài liệu/code không phù hợp và rà soát repo core.

## Quyết định chính
1. **Loại bỏ các tính năng khám sức khỏe bên trong (tiếng ho, nhịp tim, huyết áp, đồng hồ thông minh):** Do thiếu thiết bị vật lý chuyên dụng, thiếu dữ liệu y tế chuẩn và độ phức tạp vượt phạm vi phần mềm Web–App.
2. **Thay thế bằng Theo dõi Lối sống (Lifestyle Tracking):** Số km/bước đi mỗi ngày, khung giờ thức dậy/đi ngủ, phát hiện bất thường sinh hoạt (quá giờ dậy, bất động lâu ban ngày) bằng Python (`yzhao062/pyod`).
3. **Chốt 6 Repo GitHub Core giấy phép mở:** `fastapi/fastapi` (MIT), `yzhao062/pyod` (BSD-2-Clause), `SYSTRAN/faster-whisper` (MIT), `PaddlePaddle/PaddleOCR` (Apache-2.0), `DepthAnything/Depth-Anything-V2` (Apache-2.0), `google-ai-edge/mediapipe` (Apache-2.0).
4. **Ban hành `quy_tac_lam_viec.md` và `.gitignore`:** Chuẩn hóa quy trình lưu log trao đổi, branching, changelog có kiểm soát, cập nhật `tree.txt` và bảo mật dữ liệu cá nhân/API key.
