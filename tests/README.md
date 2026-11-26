# Tests và báo cáo rà soát

Thư mục này chứa test hồi quy nhẹ, checklist và báo cáo rà soát mã nguồn. Test không nạp checkpoint huấn luyện hay gọi dịch vụ bên ngoài.

Chạy thủ công khi cần:

```powershell
python -m unittest discover -s tests -v
```

Các test hiện có tập trung vào cú pháp Python, kiểm tra payload cảm biến và hành vi khung hình trống của vision engine. Bộ test tích hợp/model sẵn có vẫn nằm trong `code/evaluation/` và `code/test_training_pipelines.py`.
