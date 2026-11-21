# Đánh giá test Gaze v3 đã khóa

## Hai input cần gắn

1. Dataset ảnh **dmd_1_gaze_faceeyes_v1** đã upload ở lượt v3. Không cần upload lại.
2. Upload `D:\hard\driver_monitoring\exports\gaze_v3_locked_seed43.zip` thành dataset Private mới, ví dụ **gaze-v3-locked-seed43**. Gói này chứa best.pt và cấu hình đã khóa, không cần upload cả sáu model.

## Notebook

Import `D:\hard\driver_monitoring\kaggle_dmd_1_gaze_test.ipynb` vào notebook Kaggle mới. Gắn đúng hai input trên, chọn GPU T4. Internet không bắt buộc: notebook dựng ResNet18 với pretrained=False rồi nạp toàn bộ checkpoint.

Chọn Save Version → Save & Run All. Không có epoch, optimizer, tìm ngưỡng hoặc train lại. Notebook chỉ đánh giá 607 mẫu test của người 7, 23, 36 bằng argmax 9 lớp, giữ nguyên cách crop và chuẩn hóa.

Tải ZIP `gaze_final_test_<thời gian>.zip` và gửi lại. Gói kết quả gồm test_report.json, test_predictions.npz, per_class.csv, gaze_lock.json và COMPLETE.json. Giữ kết quả kể cả khi thấp hơn validation; không dùng điểm test để chọn lại seed hoặc điều chỉnh ngưỡng.

## Quyết định khóa

- ResNet18 dùng chung encoder mặt và mắt, seed43, epoch7.
- Chọn bằng validation macro-F1 79,56%, accuracy 80,62%.
- SHA256 checkpoint: `9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717`.
- Thứ tự lớp và metadata dataset được kiểm tra trong notebook; sai input sẽ dừng.
- Chỉ khóa bộ phân loại vùng nhìn và quy tắc argmax. Chưa khóa ngưỡng cảnh báo hoặc điều kiện thời gian.

## Phạm vi và kiểm thử

Đã kiểm thử luồng đánh giá bằng dữ liệu giả trên CPU, checkpoint hash, split/count và việc chỉ mở ảnh test; chưa đánh giá test DMD thật. Notebook không có chức năng training. Kết quả là chỉ số vùng nhìn từng frame, chưa đo số báo nhầm mỗi giờ hoặc độ trễ cảnh báo. Sau khi đọc test report mới chuyển sang tích hợp webcam và đánh giá chính sách cảnh báo trên video riêng.
