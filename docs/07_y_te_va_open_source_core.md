# Nghiên cứu Phân hệ Y tế (Nhận diện Tiếng ho) & GitHub Open-Source Core

## 1. Phân hệ Giám sát Y tế Thụ động (Medical Audio Monitoring)

Khi người khiếm thị sống một mình, việc theo dõi các triệu chứng hô hấp hoặc sự cố sức khỏe đột xuất thông qua âm thanh mang lại giá trị cảnh báo sớm rất cao mà không cần thao tác phức tạp:

- **Đối tượng nhận diện:**
  - **Tiếng ho (Cough):** Đếm tần suất ho theo giờ/ngày, phát hiện chuỗi ho kéo dài bất thường.
  - **Tiếng hắt hơi / Khò khè (Sneeze / Respiratory distress):** Theo dõi dấu hiệu cảm cúm, dị ứng hoặc khó thở.
  - **Âm thanh khẩn cấp (Emergency keywords / Distress):** Kết hợp nhận diện từ khóa kêu cứu khi người dùng không thể chạm vào điện thoại.
- **Pipeline xử lý bằng Python:**
  1. Thu âm luồng audio nền (chia cửa sổ thời gian ngắn, ví dụ 1–3 giây, lọc tạp âm).
  2. Dùng **`librosa`** trích xuất đặc trưng âm thanh: **Mel-Spectrogram** và **MFCC** (Mel-Frequency Cepstral Coefficients).
  3. Đưa qua mô hình Deep Learning (CNN / GRU / CRNN) huấn luyện bằng **Python** (`TensorFlow/Keras` hoặc `PyTorch`) để phân loại âm thanh.
  4. Lưu log tần suất; nếu vượt ngưỡng cảnh báo, gửi thông báo ngay về thiết bị người thân.

## 2. Danh sách Repo GitHub Mã nguồn mở làm Core (Permissive License)

Để đảm bảo tính hợp pháp khi phát triển và không vướng bản quyền đóng (như `AGPL-3.0`), hệ thống ưu tiên kế thừa các repo dùng giấy phép **MIT**, **Apache-2.0**, hoặc **ISC**:

| Repository GitHub | Giấy phép | Ngôn ngữ / Stack | Vai trò trong Core của dự án |
| :--- | :--- | :--- | :--- |
| [`wadhwaniai/cough-against-covid`](https://github.com/wadhwaniai/cough-against-covid) | **Apache-2.0** | Python, Deep Learning | Tham khảo pipeline phân tích âm thanh ho & dữ liệu y tế |
| [`SCIA-Premium/CoughClassifier`](https://github.com/SCIA-Premium/CoughClassifier) | **MIT** | Python, Librosa, Keras | Core trích xuất Mel-Spectrogram & phân loại tiếng ho |
| [`anu-shrivastava/DL-based-Cough-Sneeze-Detector`](https://github.com/anu-shrivastava/DL-based-Cough-Sneeze-Detector) | **MIT** | Python, TF/Keras, GRU, Librosa | Core phát hiện đồng thời tiếng ho và hắt hơi |
| [`librosa/librosa`](https://github.com/librosa/librosa) | **ISC** (≈ MIT) | Python | Thư viện chuẩn xử lý tín hiệu âm thanh (Audio DSP) |
| [`openai/whisper`](https://github.com/openai/whisper) | **MIT** | Python, PyTorch | Nhận diện giọng nói (Speech-to-Text) hỗ trợ tiếng Việt |
| [`rhasspy/piper`](https://github.com/rhasspy/piper) | **MIT** | Python / ONNX | Tổng hợp giọng nói (Text-to-Speech) nhanh, chạy local |
| [`google-ai-edge/mediapipe`](https://github.com/google-ai-edge/mediapipe) | **Apache-2.0** | Python / C++ | Thị giác máy tính & nhận diện vật thể (tránh rủi ro AGPL-3.0 của `ultralytics/ultralytics`) |

> **Lưu ý về giấy phép:** Nếu về sau dự án có hướng thương mại hóa hoặc đóng gói phần mềm kín, cần **tránh dùng trực tiếp** các thư viện mang giấy phép **AGPL-3.0** (ví dụ `ultralytics/ultralytics` yêu cầu mở toàn bộ source code hoặc mua license thương mại) và ưu tiên nhóm **MIT / Apache-2.0 / ISC** ở bảng trên.

