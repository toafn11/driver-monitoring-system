# Nhật ký so sánh kiến trúc, 19/12/2026

## Lý do
Mục tiêu 3 của thuyết minh nêu ví dụ MobileNetV2, YOLOv8, ResNet. Báo cáo ngày 08/10/2026 ghi mục này "Chưa hoàn thành".

## Đã làm
- Thêm `mobilenet_v2` và `yolov8n_cls` vào `training/dmd_train.py`; cách train các kiến trúc cũ không đổi.
- Thêm `training/architecture_compare.py`, `tools/build_architecture_compare_notebook.py`, notebook `kaggle_so_sanh_kien_truc.ipynb`.
- `tools/build_distraction_v2_notebook.py`: chỉ ghi notebook khi chạy trực tiếp, để builder mới dùng lại được.
- Kiểm tra trước khi train: 15 unit test liên quan đạt; notebook chạy hết trên 153 ảnh thật (CPU, trọng số ngẫu nhiên); ZIP dữ liệu đủ 23.558 ảnh, đúng hash.
- Chạy trên Kaggle T4 (dataset `dmd_3_distraction11_v1`): 3 kiến trúc × seed 42/43/44.
- Tính lại accuracy và macro-F1 của cả 9 lượt từ file dự đoán: khớp.

## Kết quả (trung bình ± độ lệch chuẩn của 3 seed)
| Mô hình | Macro-F1 validation | Macro-F1 test | Accuracy test | CPU 1 luồng | GPU T4 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 81,90 ± 0,49 | 81,10 ± 1,35 | 86,71 ± 1,10 | 55,01 ms | 3,01 ms |
| MobileNetV2 | 77,87 ± 1,53 | 77,23 ± 3,53 | 83,38 ± 4,20 | 22,31 ms | 5,14 ms |
| YOLOv8n-cls | 68,28 ± 2,52 | 70,78 ± 1,39 | 75,63 ± 2,69 | 13,25 ms | 3,22 ms |

Quyết định theo validation: giữ ResNet18. Không thay checkpoint đã khóa; số 77,96% macro-F1 test của nhánh hành vi trong báo cáo vẫn giữ nguyên.

## Giới hạn
- Test chỉ có 3 người và đã từng được mở cho ResNet18.
- Dùng chung một cấu hình train, chưa tinh chỉnh riêng từng mô hình.
- Mới so sánh đủ ở nhánh hành vi. Nhánh mắt/ngáp chưa có đối chứng kiến trúc.
- Tốc độ chỉ tính riêng mạng, không phải FPS toàn hệ thống.

## Minh chứng
- `reports/architecture_comparison_20261219/`: số liệu và SHA256 của ZIP gốc.
- ZIP gốc `so_sanh_kien_truc_20261219_033311_487905_ket_qua.zip` (có dự đoán từng ảnh) được giữ riêng, không đưa vào Git.
