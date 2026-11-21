# Gaze v2: lượt thử nghiệm tiếp theo

## Đã xác minh

- 2.435 mẫu có nhãn và annotation_frame khớp JSON phát hành; hash các annotation khớp audit gốc.
- Độ lệch camera mặt của cả 16 session bằng 0. Công thức đồng bộ được đối chiếu với `checkFrameInStream` trong công cụ DEx của Vicomtech: https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/blob/master/exploreMaterial-tool/accessDMDAnn.py
- Chưa có bằng chứng lỗi gán nhãn trong pipeline. Kiểm tra này không chứng minh tất cả nhãn do con người gán đều đúng.
- 215 mẫu train và 76 mẫu validation nằm trong khoảng 15 frame tính từ biên nhãn; chưa loại bỏ hoặc sửa nhãn các mẫu này.
- Crop v1 đạt validation macro-F1 42,24%; recall gương phải vẫn 0%. Chưa đủ để triển khai cảnh báo.

## Thay đổi trong lượt mới

Notebook `kaggle_dmd_1_gaze_v2.ipynb` chạy tuần tự 6 lượt:

| Kiến trúc | Seed | Chính sách |
|---|---|---|
| MobileNetV3 Small | 42, 43, 44 | Giữ thống kê BatchNorm pretrained |
| ResNet18 | 42, 43, 44 | Giữ thống kê BatchNorm pretrained |

Giữ nguyên dataset crop, nhãn, split, batch 64, learning rate, dropout, tối đa 20 epoch và early stopping 5 epoch. Với MobileNet seed 42, thay đổi chính so với crop v1 là chính sách BatchNorm. Chạy thêm seed để nhận biết kết quả nhạy với khởi tạo hay không; không coi seed tốt nhất là bằng chứng cải thiện ổn định. ResNet18 là thử nghiệm kiến trúc tiếp theo, chưa phải model đã được xác nhận tốt hơn.

Đây vẫn là model ảnh mặt; chưa thêm nhánh ảnh mắt hay landmark tư thế đầu. Đánh giá lượt có đối chứng này trước khi tăng độ phức tạp và tạo dataset khác.

## Các bước trên Kaggle

1. Tạo notebook mới, Import Notebook từ file `D:\hard\driver_monitoring\kaggle_dmd_1_gaze_v2.ipynb`.
2. Input: chỉ gắn dataset **dmd_1_gaze_facecrop_v1** đã upload ở lượt trước. Không cần upload lại hoặc gắn video gốc.
3. Accelerator **GPU T4**; Internet **On** để tải trọng số ImageNet. Notebook dùng một GPU.
4. Giữ nguyên cấu hình mặc định rồi Save Version → Save & Run All.
5. Tải ZIP tổng `gaze_v2_<thời gian>.zip` trong Output và gửi lại.

Notebook kiểm tra hash metadata để tránh train nhầm dataset. Sáu lượt sẽ lâu hơn một lượt trước; thời gian phụ thuộc GPU, không có số đo ResNet18 trên Kaggle tại thời điểm chuẩn bị.

## Output và cách chốt

- Mỗi lượt có best.pt, config, history, validation, dự đoán validation và hash checkpoint.
- runs.json tổng hợp từng lượt; comparison.json có trung bình/độ lệch chuẩn macro-F1 theo kiến trúc, recall lớp thấp nhất và macro-F1 tài xế thấp nhất.
- candidate_by_mean_validation_f1 chỉ là ứng viên giữa hai cấu hình mới, không tự khẳng định tốt hơn baseline cũ hoặc đạt điều kiện triển khai.
- Cần kiểm tra gương phải/front_right, từng tài xế và độ ổn định giữa seed. Chỉ chọn model/ngưỡng bằng validation; chưa đánh giá test, chưa nối model mới vào webcam.

## Kiểm thử local

Đã kiểm tra cú pháp notebook, luồng train/evaluate/checkpoint với mạng nhỏ trên CPU, BatchNorm không cập nhật thống kê nhưng gradient vẫn truyền, test không được đọc và các kiểm tra đóng gói dữ liệu. Máy local không có torchvision trong môi trường kiểm thử; chưa chạy hai backbone pretrained hoặc GPU tại đây. Lượt Kaggle là bước xác minh hiệu quả và vận hành thực tế.
