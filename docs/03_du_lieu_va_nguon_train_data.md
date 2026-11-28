# Hướng dẫn Dữ liệu Huấn luyện (Train Data) & Nguồn Dataset Uy tín theo từng Tính năng

Tài liệu này quy định chi tiết loại dữ liệu cần chuẩn bị cho từng phân hệ trong dự án và danh sách các nguồn web / repository học thuật uy tín (kèm lưu ý giấy phép sử dụng).

---

## 1. Bảng tổng hợp Train Data & Nguồn Uy tín theo Tính năng

| Phân hệ / Tính năng | Dữ liệu cần chuẩn bị (Input / Label) | Nguồn Public Dataset uy tín (Web / Repo) | Giấy phép & Lưu ý sử dụng |
| :--- | :--- | :--- | :--- |
| **1A. Nhận diện đồ vật & sai lệch bản đồ (`map_vision`)** | Ảnh phòng khách/phòng ngủ/hành lang + bounding box (COCO/YOLO format) cho các vật: `door`, `chair`, `table`, `sofa`, `bed`, `stairs`, `fan`. `configs/indoor_map_sample.json` chỉ là fixture nghiên cứu; luồng live phải dùng bản đồ đo thực được cấu hình qua `ECHOCARE_INDOOR_MAP`. | - **COCO Dataset** ([cocodataset.org](https://cocodataset.org/))<br>- **Open Images Dataset V7** (Google, [storage.googleapis.com/openimages](https://storage.googleapis.com/openimages/web/index.html)) | **CC BY 4.0** (Dùng tự do cho cả nghiên cứu & thương mại). Pretrained `MediaPipe EfficientDet` đã train sẵn trên COCO. |
| **1B. Đo khoảng cách (mét) trong nhà (`depth_estimator.py`)** | Cặp ảnh RGB + bản đồ độ sâu (Depth map theo mét) chụp trong không gian trong nhà (phòng ở, hành lang). | - **NYU Depth V2** (New York University, [cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html))<br>- **SUN RGB-D** (Princeton University, [rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/)) | **Academic / Non-Commercial** (Chỉ dùng đánh giá/NCKH, không đóng gói thương mại trực tiếp). Có thể dùng model pretrained phù hợp; kiểm tra phiên bản, license và đường dẫn model trong cấu hình thực tế. |
| **2A. Đọc tên thuốc, liều dùng, HSD (`medicine_ocr`)** | Ảnh chụp hộp thuốc, vỉ thuốc, đơn thuốc tiếng Việt ở nhiều góc nghiêng/ánh sáng + nhãn text (`name`, `dosage`, `expiry_date`). | - **VAIPE-P** (VinUni–Illinois Smart Health Center, [vaipe.health](https://vaipe.health/) / Kaggle `vaipepill2022`)<br>- **OpenFDA Drug Labeling API** ([open.fda.gov](https://open.fda.gov/apis/drug/label/)) để chuẩn hóa tra cứu tên thuốc/dị ứng. | **VAIPE:** Academic / Research (dữ liệu bệnh viện VN).<br>**OpenFDA:** Public Domain (CC0 / dữ liệu chính phủ Mỹ). |
| **2B. Nhận diện bao bì/vỉ thuốc bằng hình ảnh (`medicine_checker.py` Lớp 2)** | 20–50 ảnh/mỗi loại hộp hoặc vỉ thuốc quen thuộc của bệnh nhân (chụp các mặt, ánh sáng yếu, hơi mờ) để train bộ phân loại ảnh / vector embedding. | - **VAIPE-Pill** (tham khảo học thuật, lưu ý không dùng đơn lẻ cho viên thuốc rời vì rủi ro nhầm lẫn cao).<br>- **Roboflow BlisterPack and Pills** ([xem ảnh/tải dataset](https://universe.roboflow.com/blisterpack/blisterpack-and-pills)): khoảng 8.7k ảnh, 2 lớp `pack`, `pills`, Object Detection, trang ghi CC BY 4.0.<br>- **Roboflow XANH_THO_DATASET_part2** ([mở dataset](https://universe.roboflow.com/tran-tho/xanh_tho_dataset_part2)): ảnh thuốc Việt Nam và nhiều lớp tên thuốc; kiểm tra lớp, chất lượng nhãn và license trên trang trước khi dùng.<br>- **Roboflow Pill Detection search** ([xem các dataset](https://universe.roboflow.com/search?q=class%3Apill)): nhiều bộ về viên thuốc, vỉ và đếm viên; chất lượng/giấy phép khác nhau theo từng dataset.<br>- **Tự chụp thực tế** (ưu tiên nhất cho 10–30 loại hộp thuốc phổ biến tại VN) lưu tại `train_data/raw/medicine_boxes/`. | Tự chụp không dính bản quyền; tuyệt đối không commit ảnh đơn thuốc thật có tên bệnh nhân lên GitHub (`.gitignore` đã chặn). Dataset Roboflow có thể không phải thuốc Việt Nam; kiểm tra license, nguồn ảnh, class và nhãn trước khi tải/dùng. |
| **3A. Đếm bước chân & Phát hiện té ngã (`step_counter.py`)** | Chuỗi thời gian cảm biến gia tốc 3 trục (`ax, ay, az`) và con quay (`gx, gy, gz`) ở tần số 20–50Hz + nhãn hành động (`walking`, `sitting`, `standing`, `fall`). | - **UCI HAR** (University of Genoa, [archive.ics.uci.edu/dataset/240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones))<br>- **WISDM** (Fordham University, [archive.ics.uci.edu/dataset/507](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset))<br>- **SisFall** (University of Antioquia, mirror Hugging Face `abys7315/Sisfall_Dataset`) | **UCI HAR / WISDM:** CC BY 4.0 (rất uy tín, chuẩn học thuật).<br>**SisFall:** CC BY 4.0 (chuyên cho phát hiện té ngã). |
| **3B. Phát hiện bất thường lối sống (`activity_monitor.py` — `PyOD`)** | Có thể dùng chuỗi CSV lịch sử sinh hoạt để thử nghiệm; trường dữ liệu và thời lượng cần xác định theo mục tiêu đánh giá. | - Dữ liệu mô phỏng để kiểm tra logic (phải ghi nhãn synthetic).<br>- **PyOD Benchmark Datasets** ([github.com/yzhao062/pyod](https://github.com/yzhao062/pyod)). | Dữ liệu mô phỏng không chứng minh hiệu quả phát hiện bất thường ở người dùng thật; không dùng F1 trên dữ liệu tự sinh làm kết quả thực nghiệm tổng quát. |
| **4. Giọng nói tiếng Việt & Từ khóa SOS (`voice_io`)** | File âm thanh `.wav` (16kHz mono) đọc các lệnh điều hướng, hỏi thuốc và từ khóa khẩn cấp (*"Cứu tôi"*, *"Tôi ổn"*, *"Tìm đường ra cửa"*) trong môi trường có tạp âm nhà ở. | - **Mozilla Common Voice (Vietnamese)** ([commonvoice.mozilla.org](https://commonvoice.mozilla.org/) / Hugging Face)<br>- **VIVOS** (AILAB ĐH KHTN TP.HCM, [huggingface.co/datasets/AILAB-VNUHCM/vivos](https://huggingface.co/datasets/AILAB-VNUHCM/vivos)) | **Common Voice:** CC0 1.0 (Public Domain, dùng được cả thương mại).<br>**VIVOS:** CC BY-NC-SA 4.0 (Chỉ dùng học thuật/NCKH). |
| **5. Nhận diện mệnh giá Tiền Việt Nam (VNĐ) *(Mới bổ sung)*** | Ảnh chụp các tờ tiền polymer VNĐ ở hai mặt, nhiều góc gấp & điều kiện ánh sáng khác nhau. | - **Roboflow Vietnamese Currency** ([xem ảnh/tải](https://universe.roboflow.com/first-qkz37/vietnamese-currency-lgi9i)): 2.2k ảnh, 9 mệnh giá từ 1.000đ đến 500.000đ, Object Detection, CC BY 4.0.<br>- **Roboflow Vietnamese Banknote** ([xem ảnh/tải](https://universe.roboflow.com/bao-vu/vietnamese-banknote)): khoảng 12k ảnh, 9 mệnh giá và lớp `VietnameseMoney`, Object Detection, CC BY 4.0.<br>- **Vietnam Money recognize** ([quan11 trên Roboflow](https://universe.roboflow.com/quan11/vietnam-money-recognize)): khoảng 1.9k ảnh; kiểm tra license và class mapping ở trang phiên bản trước khi dùng.<br>- **ASEAN Currency Detection** ([xem dataset](https://universe.roboflow.com/mata-uang/currency-detection-y4tb2)): khoảng 2.6k ảnh, gồm 10 loại tiền Đông Nam Á (có VNĐ), CC BY 4.0; ít phù hợp hơn nếu mục tiêu chỉ là phân biệt mệnh giá VNĐ.<br>- **Tự chụp thực tế** (ưu tiên để sát camera điện thoại VN). | Trang Roboflow có nút xem ảnh và tải/export theo định dạng; cần đăng nhập tùy dataset. Kiểm tra license, class, chất lượng nhãn và điều khoản phiên bản trước khi dùng. Nên tự chụp thêm 30–50 ảnh/mệnh giá ở điều kiện thực tế. |

---

## 2. Cấu trúc Dữ liệu Cần Chuẩn bị trong `train_data/`

- `train_data/raw/indoor_maps/`: Ảnh phòng + nhãn JSON/COCO các vật thể cố định & di động.
- `train_data/raw/vaipe/`: Vị trí dự kiến cho dữ liệu/metadata **VAIPE** (VinUni-Illinois Smart Health Center & VinIF), nếu đã tải và được phép sử dụng:
  - `metadata/mapping_standard.json`: 108 lớp dược phẩm chuẩn tại Việt Nam.
  - `metadata/class_names.txt`: Danh sách tên thuốc thương mại và hoạt chất.
  - `sample_images/` & `testset/`: Ảnh thực tế vỉ/viên/đơn thuốc từ nghiên cứu VAIPE.
  - Script tự động tải và đồng bộ: `python train_data/scripts/download_vaipe_dataset.py`.
- `train_data/raw/medicine_boxes/`: Vị trí dự kiến cho ảnh hộp/vỉ thuốc; ghi rõ ảnh là dữ liệu thật hay mô phỏng, nguồn và quyền sử dụng.
- `train_data/raw/lifestyle_logs/`: File CSV chuỗi thời gian sinh hoạt (`lifestyle_daily_sample.csv`) & log gia tốc từ điện thoại (`accel_stream_sample.csv`).
- `train_data/processed/`: Vị trí dự kiến cho dữ liệu đã xử lý; chỉ mô tả là sẵn sàng huấn luyện khi đã kiểm tra nội dung thực tế.
- `train_data/labels/`: Vị trí dự kiến cho nhãn và cấu hình chia tập; ghi rõ cách chia để tránh ảnh tương quan/trùng lặp giữa các tập.

---

## 3. Cách Tích hợp / Clone 6 Repo GitHub Core Đúng Chuẩn

> **Lưu ý quản trị Git:** Không `git clone` trực tiếp các repo hàng trăm MB vào trong thư mục code đang theo dõi của dự án (sẽ gây lỗi nested `.git` và phình dung lượng repo). Thay vào đó:

1. **Cài các dependency được khai báo trong repo:**
   ```bash
   pip install -r code/requirements.txt
   ```
   Danh sách gói thực tế xem trong `code/requirements.txt`; không mặc định mọi thư viện trong danh sách review đều được cài hoặc sử dụng ở mọi cấu hình.
2. **Với `DepthAnything/Depth-Anything-V2` (nếu cần chạy inference trực tiếp từ mã nguồn gốc):**
   Clone vào thư mục ngoài hoặc thư mục `external/` (khai báo trong `.gitignore`) rồi nạp vào adapter [depth_estimator.py](../code/map_vision/depth_estimator.py):
   ```bash
   git clone https://github.com/DepthAnything/Depth-Anything-V2.git external/Depth-Anything-V2
   ```
