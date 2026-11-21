# Hướng dẫn Dữ liệu Huấn luyện (Train Data) & Nguồn Dataset Uy tín theo từng Tính năng

Tài liệu này quy định chi tiết loại dữ liệu cần chuẩn bị cho từng phân hệ trong dự án và danh sách các nguồn web / repository học thuật uy tín (kèm lưu ý giấy phép sử dụng).

---

## 1. Bảng tổng hợp Train Data & Nguồn Uy tín theo Tính năng

| Phân hệ / Tính năng | Dữ liệu cần chuẩn bị (Input / Label) | Nguồn Public Dataset uy tín (Web / Repo) | Giấy phép & Lưu ý sử dụng |
| :--- | :--- | :--- | :--- |
| **1A. Nhận diện đồ vật & sai lệch bản đồ (`map_vision`)** | Ảnh phòng khách/phòng ngủ/hành lang + bounding box (COCO/YOLO format) cho các vật: `door`, `chair`, `table`, `sofa`, `bed`, `stairs`, `fan` + file JSON tọa độ mốc cố định (`configs/indoor_map_sample.json`). | - **COCO Dataset** ([cocodataset.org](https://cocodataset.org/))<br>- **Open Images Dataset V7** (Google, [storage.googleapis.com/openimages](https://storage.googleapis.com/openimages/web/index.html)) | **CC BY 4.0** (Dùng tự do cho cả nghiên cứu & thương mại). Pretrained `MediaPipe EfficientDet` đã train sẵn trên COCO. |
| **1B. Đo khoảng cách (mét) trong nhà (`depth_estimator.py`)** | Cặp ảnh RGB + bản đồ độ sâu (Depth map theo mét) chụp trong không gian trong nhà (phòng ở, hành lang). | - **NYU Depth V2** (New York University, [cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html))<br>- **SUN RGB-D** (Princeton University, [rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/)) | **Academic / Non-Commercial** (Chỉ dùng đánh giá/NCKH, không đóng gói thương mại trực tiếp). `Depth-Anything-V2-Small Metric Indoor` đã được train sẵn. |
| **2A. Đọc tên thuốc, liều dùng, HSD (`medicine_ocr`)** | Ảnh chụp hộp thuốc, vỉ thuốc, đơn thuốc tiếng Việt ở nhiều góc nghiêng/ánh sáng + nhãn text (`name`, `dosage`, `expiry_date`). | - **VAIPE-P** (VinUni–Illinois Smart Health Center, [vaipe.health](https://vaipe.health/) / Kaggle `vaipepill2022`)<br>- **OpenFDA Drug Labeling API** ([open.fda.gov](https://open.fda.gov/apis/drug/label/)) để chuẩn hóa tra cứu tên thuốc/dị ứng. | **VAIPE:** Academic / Research (dữ liệu bệnh viện VN).<br>**OpenFDA:** Public Domain (CC0 / dữ liệu chính phủ Mỹ). |
| **2B. Nhận diện bao bì/vỉ thuốc bằng hình ảnh (`medicine_checker.py` Lớp 2)** | 20–50 ảnh/mỗi loại hộp hoặc vỉ thuốc quen thuộc của bệnh nhân (chụp các mặt, ánh sáng yếu, hơi mờ) để train bộ phân loại ảnh / vector embedding. | - **VAIPE-Pill** (tham khảo học thuật, lưu ý không dùng đơn lẻ cho viên thuốc rời vì rủi ro nhầm lẫn cao).<br>- **Tự chụp thực tế** (ưu tiên nhất cho 10–30 loại hộp thuốc phổ biến tại VN) lưu tại `train_data/raw/medicine_boxes/`. | Tự chụp không dính bản quyền; tuyệt đối không commit ảnh đơn thuốc thật có tên bệnh nhân lên GitHub (`.gitignore` đã chặn). |
| **3A. Đếm bước chân & Phát hiện té ngã (`step_counter.py`)** | Chuỗi thời gian cảm biến gia tốc 3 trục (`ax, ay, az`) và con quay (`gx, gy, gz`) ở tần số 20–50Hz + nhãn hành động (`walking`, `sitting`, `standing`, `fall`). | - **UCI HAR** (University of Genoa, [archive.ics.uci.edu/dataset/240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones))<br>- **WISDM** (Fordham University, [archive.ics.uci.edu/dataset/507](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset))<br>- **SisFall** (University of Antioquia, mirror Hugging Face `abys7315/Sisfall_Dataset`) | **UCI HAR / WISDM:** CC BY 4.0 (rất uy tín, chuẩn học thuật).<br>**SisFall:** CC BY 4.0 (chuyên cho phát hiện té ngã). |
| **3B. Phát hiện bất thường lối sống (`activity_monitor.py` — `PyOD`)** | Bảng CSV lịch sử sinh hoạt cá nhân tối thiểu 14–30 ngày/người: `date, distance_km, steps, wakeup_time, sleep_time, max_inactive_min, med_adherence_rate, is_anomaly`. | - **Tự sinh dữ liệu mô phỏng (Synthetic Logs)** cho giai đoạn demo/NCKH (kịch bản bình thường vs quên uống thuốc/ngủ quá giờ/bất động 180 phút) lưu tại `train_data/raw/lifestyle_logs/`.<br>- **PyOD Benchmark Datasets** ([github.com/yzhao062/pyod](https://github.com/yzhao062/pyod)). | Tự sinh dữ liệu mô phỏng giúp kiểm soát chính xác tỷ lệ báo động giả (False Positive Rate) khi chấm điểm F1-Score. |
| **4. Giọng nói tiếng Việt & Từ khóa SOS (`voice_io`)** | File âm thanh `.wav` (16kHz mono) đọc các lệnh điều hướng, hỏi thuốc và từ khóa khẩn cấp (*"Cứu tôi"*, *"Tôi ổn"*, *"Tìm đường ra cửa"*) trong môi trường có tạp âm nhà ở. | - **Mozilla Common Voice (Vietnamese)** ([commonvoice.mozilla.org](https://commonvoice.mozilla.org/) / Hugging Face)<br>- **VIVOS** (AILAB ĐH KHTN TP.HCM, [huggingface.co/datasets/AILAB-VNUHCM/vivos](https://huggingface.co/datasets/AILAB-VNUHCM/vivos)) | **Common Voice:** CC0 1.0 (Public Domain, dùng được cả thương mại).<br>**VIVOS:** CC BY-NC-SA 4.0 (Chỉ dùng học thuật/NCKH). |
| **5. Nhận diện mệnh giá Tiền Việt Nam (VNĐ) *(Mới bổ sung)*** | Ảnh chụp các tờ tiền polymer VNĐ (10.000đ, 20.000đ, 50.000đ, 100.000đ, 200.000đ, 500.000đ) ở 2 mặt, nhiều góc gấp & điều kiện ánh sáng khác nhau. | - **Tự chụp thực tế** (ưu tiên hàng đầu để sát camera điện thoại VN)<br>- **Roboflow Universe / Kaggle** (*Vietnamese Banknotes / Vietnam Currency Dataset* — kiểm tra kỹ license từng bộ trước khi dùng). | Nên tự chụp tối thiểu 30–50 ảnh/mệnh giá để tránh lệch ánh sáng thực tế và hoàn toàn chủ động bản quyền. |

---

## 2. Cấu trúc Dữ liệu Cần Chuẩn bị trong `train_data/`

- `train_data/raw/indoor_maps/`: Ảnh phòng + nhãn JSON/COCO các vật thể cố định & di động.
- `train_data/raw/vaipe/`: Dữ liệu và metadata từ dự án **VAIPE** (VinUni-Illinois Smart Health Center & VinIF):
  - `metadata/mapping_standard.json`: 108 lớp dược phẩm chuẩn tại Việt Nam.
  - `metadata/class_names.txt`: Danh sách tên thuốc thương mại và hoạt chất.
  - `sample_images/` & `testset/`: Ảnh thực tế vỉ/viên/đơn thuốc từ nghiên cứu VAIPE.
  - Script tự động tải và đồng bộ: `python train_data/scripts/download_vaipe_dataset.py`.
- `train_data/raw/medicine_boxes/`: Bộ ảnh mô phỏng chân thực quy chuẩn vỉ/hộp thuốc Việt Nam lưu hành thực tế (Vỉ nhôm Alu-Alu phản quang ánh kim, vỉ bấm PVC trong suốt thấy viên nang 2 màu / viên nén dài có rãnh bẻ đôi, hộp thuốc chuẩn Bộ Y Tế kèm SĐK, logo Rx, mã vạch và nhà sản xuất DHG/Imexpharm/Stada/Hataphar).
- `train_data/raw/lifestyle_logs/`: File CSV chuỗi thời gian sinh hoạt (`lifestyle_daily_sample.csv`) & log gia tốc từ điện thoại (`accel_stream_sample.csv`).
- `train_data/processed/`: Đặc trưng đã trích xuất sẵn sàng đưa vào huấn luyện (`map_features/`, `lifestyle_features/`).
- `train_data/labels/`: File nhãn chuẩn dùng chia tập **70% Train / 15% Validation / 15% Test**.

---

## 3. Cách Tích hợp / Clone 6 Repo GitHub Core Đúng Chuẩn

> **Lưu ý quản trị Git:** Không `git clone` trực tiếp các repo hàng trăm MB vào trong thư mục code đang theo dõi của dự án (sẽ gây lỗi nested `.git` và phình dung lượng repo). Thay vào đó:

1. **Cài trực tiếp qua `pip` (ưu tiên cho 5 thư viện):**
   ```bash
   pip install -r code/requirements.txt
   ```
   Bao gồm: `fastapi`, `uvicorn`, `pyod`, `faster-whisper`, `paddleocr`, `mediapipe`.
2. **Với `DepthAnything/Depth-Anything-V2` (nếu cần chạy inference trực tiếp từ mã nguồn gốc):**
   Clone vào thư mục ngoài hoặc thư mục `external/` (khai báo trong `.gitignore`) rồi nạp vào adapter [depth_estimator.py](../code/map_vision/depth_estimator.py):
   ```bash
   git clone https://github.com/DepthAnything/Depth-Anything-V2.git external/Depth-Anything-V2
   ```
