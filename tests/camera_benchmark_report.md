# Báo cáo benchmark camera/model offline

## Lần chạy 2026-11-29 — YOLO tiền VNĐ trên tập validation

- **Checkpoint:** `models/vnd_currency_yolo.pt` (3.134.651 tham số; 8,6 GFLOPs theo Ultralytics).
- **Dữ liệu:** `train_data/raw/vnd_currency_yolo/valid/images`; 2.391 ảnh, 2.424 bounding box, gồm 3 ảnh nền và 0 ảnh lỗi. Nhãn lớp lấy từ tập validation YOLO đi cùng dữ liệu.
- **Cấu hình:** Ultralytics 8.4.216, Python 3.11.9, PyTorch 2.15.0+cpu; CPU AMD Ryzen 7 7730U with Radeon Graphics; CPU only, ảnh 416 px, batch 8, workers 0.
- **Lệnh logic:** `YOLO("models/vnd_currency_yolo.pt").val(data="train_data/raw/vnd_currency_yolo/data.yaml", split="val", imgsz=416, batch=8, device="cpu", workers=0, plots=False)`.
- **Kết quả:** precision 0,3989; recall 0,7105; mAP50 0,5111; mAP50–95 0,4369.
- **Thời gian mỗi ảnh:** preprocess 0,688 ms; inference 24,694 ms; postprocess 0,865 ms. Tương đương khoảng 40,5 ảnh/giây cho riêng inference (`1000 / 24,694`), không gồm camera, truyền mạng, giải mã khung hình hay cập nhật giao diện.

### Kết quả theo lớp

| Lớp | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| 100k | 0,3769 | 0,4094 | 0,3198 | 0,2706 |
| 10k | 0,3822 | 0,5244 | 0,3561 | 0,2945 |
| 1k | 0,5518 | 0,7449 | 0,6158 | 0,5486 |
| 200k | 0,5200 | 0,8567 | 0,7206 | 0,5982 |
| 20k | 0,4079 | 0,6168 | 0,3995 | 0,3427 |
| 2k | 0,3506 | 0,8595 | 0,5733 | 0,4919 |
| 500k | 0,3442 | 0,6926 | 0,3865 | 0,3451 |
| 50k | 0,2744 | 0,9336 | 0,6385 | 0,5220 |
| 5k | 0,3820 | 0,7562 | 0,5901 | 0,5182 |

## Diễn giải và giới hạn

- Đây là kết quả đánh giá offline trên split validation, không phải benchmark camera trực tiếp và không đại diện cho hiệu năng ngoài tập dữ liệu này.
- Precision/recall và mAP là chỉ số phát hiện bounding box, không phải độ chính xác đọc mệnh giá cuối cùng của pipeline kết hợp OCR/CNN.
- FPS suy ra chỉ phản ánh inference model CPU; không dùng nó làm FPS camera end-to-end hoặc so trực tiếp với số đo điện thoại.
- Mẫu [`camera_benchmark_template.csv`](./camera_benchmark_template.csv) vẫn để trống cho lần đo điện thoại thật: cần thiết bị, trình duyệt, luồng mạng và cách đo thời gian từ capture đến kết quả UI.
