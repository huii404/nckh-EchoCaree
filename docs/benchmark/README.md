# Benchmark Model `echocare_merged_v2_best.pt`

Tài liệu này tổng hợp các số liệu đánh giá thực nghiệm từ quá trình gộp mô hình nền **YOLOv8n (80 lớp COCO)** với bộ dữ liệu chuyên biệt **Tiền Việt Nam (9 mệnh giá) và Thuốc (`pill`)**, tạo thành mô hình hợp nhất **90 lớp** (`models/echocare_vision/echocare_merged_v2_best.pt`) dùng mặc định trong EchoCare.

---

## 1. Mục tiêu và Phương pháp gộp dữ liệu

Thay vì chạy song song 2–3 model riêng lẻ (gây tăng độ trễ trên CPU và phức tạp hóa luồng suy luận thời gian thực), EchoCare sử dụng chiến lược **Replay Fine-tuning** để gộp chung vào một checkpoint duy nhất:

- **Mô hình nền (Base Model):** `models/echocare_vision/yolov8n-coco.pt` (80 lớp COCO gốc, ID `0–79`).
- **Tập dữ liệu chuyên biệt (Specialist Dataset):** 10 lớp (ID `80–89`, dịch chuyển `+80` so với COCO), gồm:
  - **9 mệnh giá tiền Việt Nam:** `1k`, `2k`, `5k`, `10k`, `20k`, `50k`, `100k`, `200k`, `500k`.
  - **1 lớp thuốc:** `pill`.
- **Chống quên kiến thức gốc (Anti-Catastrophic Forgetting):** Trong `runs/train_currency_medicine/prepare_merged_dataset.py`, tập `COCO 2017 val` được chia theo tỷ lệ cố định `80/10/10` (`seed=20261202`) và lặp lại `coco_repeats=3` lần trong tập huấn luyện (`train`) để cân bằng phân bố với dữ liệu tiền/thuốc.
- **Cấu hình huấn luyện (`runs/train_currency_medicine/coco_vnd_pill_replay_v2-2/args.yaml`):**
  - Kiến trúc: YOLOv8n (`task=detect`), `imgsz=416`, `batch=8`, `device=cpu`.
  - Tối ưu hóa: `AdamW`, `lr0=0.000106`, `lrf=0.01`, `weight_decay=0.0005`, `epochs=5` (giai đoạn resume hoàn tất), `seed=20261202`.

---

## 2. Kết quả Benchmark tổng hợp (Combined Held-Out Test — 90 lớp)

Nguồn số liệu: `runs/eval_currency_medicine/replay_v2_test/metrics_summary.json`

| Chỉ số đánh giá | Giá trị | Ý nghĩa |
|---|---|---|
| **Precision** | `0.5866` (58.66%) | Độ chính xác dự đoán trên toàn bộ 90 lớp |
| **Recall** | `0.3938` (39.38%) | Tỷ lệ phát hiện đúng trên toàn bộ 90 lớp |
| **mAP50 (All 90 classes)** | `0.4405` (44.05%) | Trung bình mAP@0.50 trên tập kiểm thử gộp |
| **mAP50-95 (All 90 classes)** | `0.3181` (31.81%) | Trung bình mAP@0.50:0.95 trên tập kiểm thử gộp |
| **COCO 80-class mean mAP50** | `0.2907` (29.07%) | Trung bình mAP50 của 80 lớp COCO trong tập test gộp |
| **Specialist 10-class mAP50** | `0.5369` (53.69%) | Trung bình mAP50 của 9 mệnh giá tiền + thuốc |

---

## 3. Chi tiết hiệu năng 10 lớp Tiền Việt Nam & Thuốc

Các lớp chuyên biệt đạt trung bình **mAP50 = 0.5369**, chứng minh mô hình hợp nhất đã học được đặc trưng nhận diện tiền tệ và thuốc trên cùng trọng số với vật thể thường ngày:

| Class ID | Nhãn lớp | Tên hiển thị tiếng Việt (`navigation.py`) | mAP50 | Đánh giá sơ bộ |
|---|---|---|---|---|
| 82 | `1k` | tờ 1 nghìn đồng | `0.7777` | Tốt |
| 88 | `5k` | tờ 5 nghìn đồng | `0.7007` | Tốt |
| 86 | `500k` | tờ 500 nghìn đồng | `0.6818` | Tốt |
| 80 | `100k` | tờ 100 nghìn đồng | `0.6707` | Khá tốt |
| 83 | `200k` | tờ 200 nghìn đồng | `0.6599` | Khá tốt |
| 85 | `2k` | tờ 2 nghìn đồng | `0.5572` | Trung bình khá |
| 81 | `10k` | tờ 10 nghìn đồng | `0.4889` | Trung bình |
| 89 | `pill` | viên thuốc | `0.3927` | Cần tăng cường mẫu & góc chụp |
| 84 | `20k` | tờ 20 nghìn đồng | `0.3245` | Còn yếu, dễ nhầm ánh sáng |
| 87 | `50k` | tờ 50 nghìn đồng | `0.1145` | Lớp yếu nhất, cần bổ sung dữ liệu |

![Biểu đồ hiệu năng 10 lớp Tiền VND và Thuốc](assets/specialist_10class_map50.png)

---

## 4. Kiểm chứng chống quên (Base COCO 80 vs Merged 90)

Để chứng minh việc gộp thêm tiền và thuốc **không phá vỡ** khả năng nhận diện vật cản/đồ vật COCO gốc, cả hai checkpoint được đánh giá trên cùng tập **496 ảnh COCO replay test** (`runs/eval_currency_medicine/base80_only_coco_metrics.json` và `merged90_only_coco_metrics.json`):

| Mô hình | Số ảnh test | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| `yolov8n-coco.pt` (Base 80 lớp) | 496 | `0.5582` | `0.4579` | `0.4761` | `0.3435` |
| `echocare_merged_v2_best.pt` (Merged 90 lớp) | 496 | `0.5196` | `0.3918` | `0.4243` | `0.2945` |
| **Chênh lệch (Merged - Base)** | 496 | `-0.0386` | `-0.0661` | `-0.0518` | `-0.0490` |

**Nhận xét:** Mô hình hợp nhất giữ lại **89.1% mAP50** trên tập đối chứng COCO (`0.4243 / 0.4761`) trong khi mở rộng thêm 10 lớp tiền & thuốc trong **một lần suy luận duy nhất (single-pass inference)**.

![Biểu đồ đối chứng chống quên COCO Base 80 vs Merged 90](assets/coco_forgetting_comparison.png)

---

## 5. Tiến trình huấn luyện (5 Epochs giai đoạn hoàn tất)

Nguồn số liệu: `runs/train_currency_medicine/coco_vnd_pill_replay_v2-2/results.csv`

| Epoch | `train/box_loss` | `train/cls_loss` | `metrics/precision(B)` | `metrics/recall(B)` | `metrics/mAP50(B)` | `metrics/mAP50-95(B)` | `val/cls_loss` |
|---|---|---|---|---|---|---|---|
| 1 | `1.3564` | `2.1573` | `0.4842` | `0.3720` | `0.3965` | `0.2816` | `1.8427` |
| 2 | `1.2964` | `1.7951` | `0.5488` | `0.4067` | `0.4249` | `0.3036` | `1.4366` |
| 3 | `1.2710` | `1.6804` | `0.5329` | `0.4203` | `0.4179` | `0.3007` | `1.2472` |
| 4 | `1.2014` | `1.4779` | `0.4768` | `0.4194` | `0.4125` | `0.2949` | `1.2211` |
| 5 | `1.1697` | `1.3651` | `0.4870` | `0.4471` | `0.4333` | `0.3134` | `1.2220` |

![Biểu đồ tiến trình hội tụ huấn luyện 5 epochs](assets/training_convergence_5ep.png)

---

## 6. Bằng chứng tích hợp trong mã nguồn EchoCare

1. **Nạp model mặc định:** `app/config.py` ưu tiên chọn `models/echocare_vision/echocare_merged_v2_best.pt` khi chưa có cấu hình ghi đè qua `ECHOCARE_MODEL_PATH` hoặc `models/echocare_vision/active.txt`.
2. **Ánh xạ lệnh giọng nói & đọc nhãn tiếng Việt:** `app/vision/navigation.py` định nghĩa đầy đủ từ khóa tìm kiếm và tên đọc tiếng Việt cho cả 9 mệnh giá tiền (`1k`–`500k`) và `pill`, giúp người khiếm thị hỏi trực tiếp bằng giọng nói (ví dụ: *"Tìm tờ 100 nghìn"*, *"Tìm thuốc"*).

---

## 7. Giới hạn hiện tại và Hướng cải thiện

- **Lớp yếu cần bổ sung dữ liệu:** `50k` (`mAP50 = 0.1145`), `20k` (`0.3245`) và `pill` (`0.3927`) còn chịu ảnh hưởng của ánh sáng, góc nghiêng và độ mờ chuyển động; cần tăng cường mẫu chụp thực tế từ góc camera đeo ngực.
- **Phạm vi sử dụng:** Kết quả trên là baseline thử nghiệm; EchoCare chưa thay thế thiết bị kiểm định y tế hoặc công cụ xác thực tiền tệ chuyên dụng.
