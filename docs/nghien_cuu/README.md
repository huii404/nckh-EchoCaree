# Hồ sơ nghiên cứu mô hình

Thư mục này lưu báo cáo và hiện vật nghiên cứu có trong repo. Mỗi chỉ số cần gắn với nguồn dữ liệu, checkpoint, tập đánh giá và cấu hình chạy; ảnh minh họa huấn luyện không tự chứng minh độ chính xác triển khai.

## Mô hình tiền VNĐ

- Trọng số hiện lưu: `models/vnd_currency_yolo.pt`.
- Báo cáo và hiện vật lịch sử: [model_tien/README.md](model_tien/README.md), [model_tien/images/](model_tien/images/).
- Kiểm tra lại số liệu: các chỉ số trong `results.csv` là từ một epoch huấn luyện, không phải benchmark độc lập mới nhất. Kết quả benchmark offline 2026-11-29 được ghi trong [CHANGELOG_CODE.md](../CHANGELOG_CODE.md); cần lưu lại nguồn báo cáo nếu dùng làm minh chứng chính thức.

## Mô hình thuốc

- Trọng số hiện lưu: `models/medicine_box_classifier.pth` (kiến trúc `mobile_lite_dw`, ~181 KB, phân loại 6 nhóm thuốc).
- Benchmark thực nghiệm 2026-11-30 trên tập kiểm định `train_data/raw/medicine_boxes/splits.csv` (`test`, $n=60$): **Accuracy 88.33%**, **Macro Precision 89.16%**, **Macro Recall 88.33%**, **Macro F1 88.00%**, **Latency CPU trung bình 7.058 ms/ảnh** (P95 `7.429 ms/ảnh`). Chi tiết và biểu đồ xem [model_thuoc/README.md](model_thuoc/README.md).
- Dataset thuốc tải thêm từ Downloads và bộ train gộp đã được xóa ngày 2026-11-30 theo yêu cầu giải phóng dung lượng; các ảnh gốc/tổng hợp của 6 lớp trong `train_data/raw/medicine_boxes/` vẫn được giữ lại để tái kiểm chứng.

## Giới hạn

Mô hình tiền và thuốc là hai thành phần riêng biệt; chưa có model hợp nhất đang được sử dụng. Các kết quả được lưu trong repo là minh chứng lịch sử, không xác nhận hiệu năng trên camera điện thoại hay an toàn y tế ngoài thực tế.
