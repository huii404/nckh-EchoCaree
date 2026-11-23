# Nguồn Dataset Thực Tế & Chiến lược Huấn luyện (`train_data/raw/`)

Tài liệu này phân loại chi tiết:

1. **Phần nào BẮT BUỘC TRAIN / FINE-TUNE** và có thể tận dụng model gì.
2. **Phần nào HOÀN TOÀN KHÔNG CẦN TRAIN** (tận dụng 100% Pretrained Models hoặc Heuristic/Unsupervised Fit).
3. **Phân cấp nguồn Dataset Thuốc (Ưu tiên bộ all-in-one vừa vỉ vừa viên vs. bộ chuyên biệt).**

---

## 0. Bảng Phân Định: Cần Train vs. KHÔNG CẦN TRAIN

| Thư mục / Phân hệ                                         | Cần Train hay Không?                            | Mô hình có sẵn (Pretrained) / Công nghệ sử dụng                                                                                                                                                                                                                                                                                         | Khi nào cần Tự Train / Fine-tune?                                                                                                                                            |
| :------------------------------------------------------------ | :------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`indoor_maps/`** *(Đồ vật & Khoảng cách)*    | ❌ **KHÔNG CẦN TRAIN**                    | `MediaPipe EfficientDet-Lite0` (80 lớp COCO) + `Depth-Anything-V2-Small` (ước lượng mét Pinhole). Đều là **Pretrained 100%**.                                                                                                                                                                                                | Không cần train. Ảnh chụp chỉ dùng làm mốc tọa độ phòng (Landmarks) trong `configs/indoor_map_sample.json`.                                                       |
| **`voice_samples/`** *(Giọng nói & SOS)*          | ❌ **KHÔNG CẦN TRAIN**                    | `PhoWhisper` CT2 / `faster-whisper` (int8) của VinAI/SYSTRAN đã **Pretrained tiếng Việt**.                                                                                                                                                                                                                                       | Không cần train. File `.wav` chỉ dùng để kiểm thử độ nhạy nhận diện lệnh khẩn cấp.                                                                            |
| **`lifestyle_logs/`** *(Bước chân & Lối sống)* | ❌ **KHÔNG CẦN TRAIN DEEP LEARNING**      | Lọc EMA & phát hiện té ngã 2 pha là **thuật toán cơ chế vật lý (Rule-based)**; `PyOD` (IForest/LOF) là **học không giám sát (Unsupervised)**.                                                                                                                                                                    | Không cần thu thập dataset lớn. Mô hình tự fit tức thì (<0.1s) trên bảng CSV sinh hoạt 14–30 ngày của người dùng.                                             |
| **`vaipe/metadata/`** *(Chuẩn dược phẩm VN)*    | ❌ **KHÔNG CẦN TRAIN**                    | `mapping_standard.json` & `class_names.txt` (108 lớp dược phẩm) làm cơ sở tri thức tra cứu tên thuốc/hoạt chất.                                                                                                                                                                                                                | Là Look-up Table đối chiếu sau khi OCR đọc xong, không nạp vào mạng neuron.                                                                                           |
| **Text OCR** *(Chữ trên nhãn thuốc/tiền)*        | ❌ **KHÔNG CẦN TRAIN**                    | `PaddleOCR` (PP-OCRv6) + `VietOCR` đã **Pretrained tiếng Việt & chữ số**.                                                                                                                                                                                                                                                       | Tự động trích xuất tên thuốc, hạn dùng, chữ số mệnh giá tiền mà không cần train thêm font chữ.                                                               |
| **`vnd_currency/`** *(Tiền Polymer VNĐ)*          | ⚠️ **CÓ MODEL SẴN, CÓ THỂ FINE-TUNE** | - **Model có sẵn trong repo:** `models/vnd_currency_mobilenet.pth` (MobileNetV3-Small nhẹ 180KB, độ trễ 2–5ms).- **Model pretrained cộng đồng:** YOLOv8/YOLOv5 checkpoint tiền Việt trên Roboflow Universe.- **Pretrained OCR:** PaddleOCR tự nhận diện các số `10.000`–`500.000`.                   | Tự train/fine-tune CNN (`train_currency.py`) khi muốn nhận diện toàn bộ tờ tiền (kể cả tiền bị gập, nhăn mép, che khuất chữ số) bằng ảnh chụp thực tế. |
| **`medicine_boxes/`** *(Hộp, Vỉ & Viên thuốc)*  | ⚠️ **CÓ MODEL SẴN, CÓ THỂ FINE-TUNE** | - **Lớp 1 (OCR):** PaddleOCR/VietOCR (Pretrained).- **Lớp 2 (Visual):** MobileLiteDW `medicine_box_classifier.pth` (đã nạp sẵn).- **Lớp 3 (Vision API):** Multimodal LLM (Gemini 2.0 Flash) nhận diện tức thì mọi bao bì/hướng dẫn.- **Pretrained cộng đồng:** Baseline YOLO VAIPE (VinUni/VinIF). | Chỉ cần fine-tune Lớp 2 cho **5–8 loại thuốc cụ thể** mà người khiếm thị uống thường ngày để chạy offline siêu tốc (3ms).                           |

---

## 1. Tiền Polymer VNĐ (`vnd_currency/`)

### Nguồn mô hình có sẵn:

- **Trong mã nguồn:** `models/vnd_currency_mobilenet.pth` + bộ kiểm chứng chữ số OCR `PaddleOCR`.
- **Pretrained Weights trên Roboflow Universe:**
  - *Vietnamese Currency Dataset (first)* (~2.000+ ảnh, có model endpoint): https://universe.roboflow.com/first-qkz37/vietnamese-currency-lgi9i
  - *Vietnam Money Recognize (quan11)* (~1.500–2.000 ảnh): https://universe.roboflow.com/quan11/vietnam-money-recognize

---

## 2. Dataset Thuốc: Vỉ Thuốc, Viên Thuốc & Hộp Thuốc

Khi thu thập dataset cho bài toán nhận diện thuốc của người khiếm thị, **thứ tự ưu tiên như sau**:

### ⭐ ƯU TIÊN SỐ 1: Dataset TOÀN BỘ (All-in-One: Vừa Vỉ thuốc, Vừa Viên thuốc, Vừa Hộp thuốc & Chuẩn Việt Nam)

1. **VAIPE Dataset (Visual AI for Pharmaceutical/Prescription Evaluation - VinUni & VinIF)**

   - **Đặc điểm:** Đây là bộ dữ liệu chuẩn y tế số 1 tại Việt Nam, phục vụ cuộc thi quốc gia AI4Life.
   - **Thành phần:**
     - **Viên thuốc (Pills/Tablets/Capsules):** Ảnh chụp chi tiết từng viên thuốc (dạng tròn, viên nang 2 màu, viên có khía bẻ đôi).
     - **Vỉ thuốc & Hộp thuốc (Blister packs & Boxes):** Bao gồm cả vỉ nhôm Alu-Alu, vỉ bấm PVC trong suốt và vỏ hộp thuốc chuẩn các hãng dược Việt Nam (DHG, Imexpharm, Sanofi, Stada...).
     - **Đơn thuốc & Nhãn:** Phục vụ đối chiếu đơn thuốc và tra cứu 108 loại hoạt chất chuẩn.
   - **Nguồn tải:**
     - Kaggle Mirror: https://www.kaggle.com/datasets/anhduy091100/vaipe-minimal-dataset
     - Script tải tự động trong repo: `python train_data/scripts/download_vaipe_dataset.py`
     - Từ điển dược phẩm Long Châu (Hugging Face): https://huggingface.co/datasets/mtue29/vietnamese-medical-dataset
2. **BlisterPack and Pills Dataset (Roboflow Universe)**

   - **Link:** https://universe.roboflow.com/blisterpack/blisterpack-and-pills
   - **Đặc điểm:** Gán nhãn bounding box đồng thời cả khung vỉ thuốc (`blister_pack`) và từng viên thuốc (`pill`) bên trong vỉ trên cùng 1 ảnh.

---

### 🔹 ƯU TIÊN SỐ 2: Từng Dataset Tách Riêng (Nếu cần giải quyết độc lập từng bài toán)

#### A. Nhóm chỉ chuyên Vỉ thuốc & Hộp thuốc (Blister Packs & Packaging):

- **Medicine-BOX Dataset** (Roboflow): Nhận diện khung vỏ hộp thuốc.https://universe.roboflow.com/project-fmpby/medicine-box
- **BlisterPack Segmentation** (Roboflow): Phân đoạn đường viền và mặt lưng vỉ thuốc.https://universe.roboflow.com/teste/blisterpack
- **Drug Name Detection** (Roboflow): Hơn 1.800 ảnh vùng chữ tên thuốc và hạn dùng trên bao bì.https://universe.roboflow.com/kabul-university-evptq/drug-name-detection
- **Cộng đồng Roboflow VN:** Tìm kiếm nhãn `nhan-dien-vi-thuoc` hoặc `phan-loai-thuoc`.
  https://universe.roboflow.com/search?q=nhan+dien+thuoc

#### B. Nhóm chỉ chuyên Viên thuốc rời (Pill Detection & Identification):

- **Roboflow Pill Detection:**https://universe.roboflow.com/search?q=pill%20detection
- **NIH Pillbox Dataset (National Library of Medicine - Hoa Kỳ):** Hàng chục nghìn ảnh viên thuốc chuẩn hóa theo hình dạng (tròn, bầu dục, tam giác), màu sắc, đường khía và ký hiệu dập nổi.
- **EpillID Benchmark Dataset:** Dữ liệu ảnh chụp viên thuốc rời trong điều kiện ánh sáng thực tế.

---

## 3. Hướng dẫn Tải & Đặt Dữ liệu vào `train_data/raw/`

1. Tải ảnh/dataset từ Roboflow hoặc Kaggle.
2. Giải nén và đưa vào đúng thư mục con:
   - `train_data/raw/vnd_currency/<menh_gia>/` (ví dụ: `10000`, `20000`, `50000`, `100000`, `200000`, `500000`)
   - `train_data/raw/medicine_boxes/<ten_thuoc>/` (ví dụ: `paracetamol_500mg`, `amoxicillin_500mg`...)
3. Chạy script xác thực tính toàn vẹn dữ liệu:
   ```powershell
   python train_data/scripts/validate_datasets.py
   ```
