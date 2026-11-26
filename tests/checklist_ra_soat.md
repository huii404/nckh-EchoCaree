# Checklist rà soát

- [x] Liệt kê cấu trúc mã nguồn và test đang có.
- [x] Kiểm tra các thay đổi chưa commit để tránh ghi đè.
- [x] Thêm test nhẹ cho các bất biến không phụ thuộc model.
- [x] Xóa code thừa (22 mục / 14 file) và import không dùng trong API server.
- [x] Chạy bộ test: `python -m unittest discover -s tests -p "test_*.py"` -> 96 test, OK (1 skipped). Đã sửa 4 lỗi trong test_e2e_acceptance.py.
- [x] Benchmark Original vs Optimized (22 mục) trong `tests/test_benchmarks_*.py`, đo trên CPU máy dev.
- [ ] Đo benchmark trên thiết bị mục tiêu và bộ dữ liệu đại diện.
- [ ] Tìm nguyên nhân 1 lần chạy full-suite báo exit code 1 (lần chạy lại thì OK); nghi test phụ thuộc thời gian/benchmark.
- [ ] Tách API server/UI lớn sau khi có kiểm thử tích hợp đầy đủ.
