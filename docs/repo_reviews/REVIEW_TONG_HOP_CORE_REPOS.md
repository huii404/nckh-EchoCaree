# Rà soát & Review các Repository GitHub Core (Định hướng Web – App – Lifestyle)

Danh sách dưới đây là ghi nhận tại thời điểm rà soát; số sao, trạng thái hoạt động, giấy phép và yêu cầu cài đặt có thể thay đổi. README tham khảo được lưu tại [readmes/](./readmes). Hãy kiểm tra lại upstream và giấy phép của đúng phiên bản trước khi phân phối hoặc sử dụng thương mại.

## 1. Các Repo đã LOẠI BỎ (Do đổi định hướng bỏ khám bên trong hoặc không đạt chuẩn)

| Repo cũ | Lý do loại bỏ |
| :--- | :--- |
| `SCIA-Premium/CoughClassifier`, `wadhwaniai/cough-against-covid`, `anu-shrivastava/DL-based-Cough-Sneeze-Detector` | Đã bỏ phân hệ nhận diện tiếng ho (không đủ dữ liệu y tế chuẩn); các repo này cũng yếu (0–6 stars) hoặc đã Archived. |
| `librosa/librosa`, `speechbrain/speechbrain` | Không còn cần phân tích âm học y tế chuyên sâu (ho, khàn tiếng, nói ngọng). |
| `hbldh/bleak` | Đã bỏ kết nối đồng hồ đo nhịp tim/huyết áp (không đủ thiết bị vật lý chuyên dụng). |
| `rhasspy/piper` / `OHF-Voice/piper1-gpl` | Bản MIT cũ đã Archived (08/2025); bản mới đổi sang GPL-3.0 (copyleft). |
| `isl-org/MiDaS`, `ultralytics/ultralytics` | MiDaS đã Archived (2024); Ultralytics dính giấy phép AGPL-3.0. |

## 2. Sáu Repo được tham khảo làm Core

| STT | Repository | Stars | Giấy phép | Cập nhật | Vai trò làm nền/bàn đạp trong dự án | README gốc |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | **`fastapi/fastapi`** | 104,972 | **MIT** | 2026-11-18 | **Backend Web/App Core:** Xây dựng API kết nối giữa Web/Mobile App và các module Python ML (nhật ký thuốc, biểu đồ lối sống, Smart SOS). | [README](./readmes/fastapi_fastapi_README.md) |
| 2 | **`yzhao062/pyod`** | 10,097 | **BSD-2-Clause** | 2026-11-12 | **Phân tích Bất thường Lối sống (Lifestyle Anomaly Detection):** Phát hiện lệch khung giờ thức dậy/ngủ, số km đi/ngày giảm đột ngột hoặc bất động bất thường. | [README](./readmes/yzhao062_pyod_README.md) |
| 3 | **`SYSTRAN/faster-whisper`** | 26,877 | **MIT** | 2026-11-12 | **Giọng nói (STT) & Từ khóa SOS:** Nhanh gấp 4x `openai/whisper`, hỗ trợ `int8` CPU, đóng gói sẵn PyAV không cần FFmpeg rời. | [README](./readmes/SYSTRAN_faster-whisper_README.md) |
| 4 | **`PaddlePaddle/PaddleOCR`** | 92,927 | **Apache-2.0** | 2026-09-16 | **Quản lý thuốc (OCR):** Nhẹ, hỗ trợ 100+ ngôn ngữ (có tiếng Việt), đọc tên thuốc, liều dùng, hạn sử dụng từ ảnh hộp/đơn thuốc. | [README](./readmes/PaddlePaddle_PaddleOCR_README.md) |
| 5 | **`DepthAnything/Depth-Anything-V2`** | 9,179 | **Apache-2.0** | 2026-03-24 | **Đo khoảng cách (mét):** Có bản Small (24.8M params) và nhánh **Metric Depth Indoor** để đọc khoảng cách mét tới đồ vật. | [README](./readmes/DepthAnything_Depth-Anything-V2_README.md) |
| 6 | **`google-ai-edge/mediapipe`** | 37,747 | **Apache-2.0** | 2026-11-19 | **Nhận diện đồ vật & Bản đồ:** Chạy thời gian thực đa nền tảng, thay thế an toàn cho `ultralytics` (AGPL-3.0). | [README](./readmes/google-ai-edge_mediapipe_README.md) |

## 3. Thư viện bổ trợ & Mô hình ML được tham khảo

Bảng dưới đây ghi nhận giấy phép theo tài liệu tham khảo tại thời điểm lập. Không suy ra rằng mọi thành phần đều được cài, được dùng trong runtime, hoặc phù hợp cho mục đích thương mại; cần kiểm tra giấy phép của phiên bản và artifact thực tế.

| Thành phần | Thư viện / Trọng số | Giấy phép | Vai trò |
| :--- | :--- | :---: | :--- |
| Deep Learning & Vision Backbone | `pytorch/pytorch` (`torch`), `pytorch/vision` (`torchvision`) | **BSD-3-Clause** | Runtime CPU cho Depth-Anything-V2 và phân loại thuốc / tiền VNĐ |
| Image Models & Transformers | `huggingface/pytorch-image-models` (`timm`), `huggingface/transformers` | **Apache-2.0** | Nạp model Depth-Anything-V2-Small và backbone MobileNet/EfficientNet |
| ONNX Inference | `microsoft/onnxruntime` | **MIT** | Suy luận tối ưu CPU cho model xuất ONNX |
| PaddleOCR Runtime | `PaddlePaddle/Paddle` (`paddlepaddle`) | **Apache-2.0** | Backend suy luận bắt buộc cho `paddleocr` đọc nhãn/đơn thuốc tiếng Việt |
| Classical ML & Serialization | `scikit-learn/scikit-learn`, `joblib/joblib` | **BSD-3-Clause** | Tiền xử lý đặc trưng, lưu/tải model PyOD & bộ phân loại |
| Config & Image I/O | `theskumar/python-dotenv` | **BSD-3-Clause** | Nạp biến môi trường từ `.env` (fallback Vision API & Smart SOS webhook) |
| Xử lý ảnh | `python-pillow/Pillow` | **HPND (MIT-CMU)** | Đọc/biến đổi ảnh PIL tương thích `transformers` & `torchvision` |
| Trọng số Depth & Vision & STT | `Depth-Anything-V2-Small` (`Metric-Indoor-Small-hf`, 24.8M), `efficientdet_lite0.tflite`, `faster-whisper` (`small`/`base`) | **Apache-2.0** / **MIT** | **Lưu ý:** Chỉ dùng bản `Depth-Anything-V2-Small` (**Apache-2.0**); **tránh** `Depth-Anything-V2-Large` vì bản Large dính **CC-BY-NC-4.0** (phi thương mại). |
