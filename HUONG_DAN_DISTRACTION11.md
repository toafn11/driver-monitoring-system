# DMD Distraction — bản đầu 11 hành vi

## Phạm vi đã xác định trước khi train

49 video camera body, 14 tài xế, session s1/s2/s3. Dữ liệu gốc có 13 hành vi; change_gear không có validation, chỉ có 9 ảnh train ở mức 2 FPS. Standstill_or_waiting chỉ có 6 ảnh train. Hai lớp này bị loại, không gộp thành safe_drive. Vì vậy kết quả bản này chỉ áp dụng cho 11 lớp còn lại, không phải toàn bộ 13 hành vi DMD.

Trích xuất hoàn tất: **23.558 ảnh**, gồm **13.000 train, 4.237 validation, 6.321 test**. Cả 11 lớp đều có mặt ở train và validation. Kết quả kiểm tra cuối lưu trong `reports/distraction11_ready.json`.

Các lớp: drinking, hair_and_makeup, phonecall_left, phonecall_right, radio, reach_backseat, reach_side, safe_drive, talking_to_passenger, texting_left, texting_right. Radio có trong tập dữ liệu nhưng việc nhận diện hành vi không tự quyết định có cảnh báo hay không.

Giữ split theo tài xế giống các phần DMD trước: train 1/6/9/10/14/28/33/37; validation 5/13/29; test 7/23/36. Không đổi split để làm đẹp điểm. Đồng bộ camera body theo frame_shift trong annotation, lấy ảnh 2 FPS, giữ toàn khung và letterbox 224×224, không lật ngang.

## File để chạy

- Dataset sau khi chuẩn bị hoàn tất: `E:\dmd_prepared\dmd_3_distraction11_v1.zip`.
- Notebook: `D:\hard\driver_monitoring\kaggle_dmd_3_distraction_v2.ipynb`.
- Script tạo dataset: `D:\hard\driver_monitoring\prepare_distraction_v2.py` (không chạy lần nữa khi thư mục đầu ra đã tồn tại).

Chỉ upload ZIP hoàn chỉnh đã được xác minh, không upload thư mục đang trích xuất.

## Kaggle

1. Upload ZIP thành dataset Private, ví dụ dmd-distraction11-v1.
2. Tạo notebook mới, Import Notebook bằng file trên máy.
3. Input chỉ gắn dataset distraction11 mới. Không cần video gốc, Gaze model, StateFarm hay Face Landmarker.
4. GPU T4, Internet On để tải trọng số ImageNet ResNet18.
5. Giữ SEEDS=[42,43,44], EPOCHS=20, BATCH_SIZE=64; Save Version → Save & Run All.
6. Gửi ZIP tổng `distraction11_<thời gian>.zip` sau khi chạy xong.

Notebook dùng ResNet18, giữ thống kê BatchNorm pretrained, cân bằng lấy mẫu theo người và lớp, early stopping sau 5 epoch fine-tune không cải thiện. Chạy ba seed tuần tự trên một GPU. Lựa chọn này là baseline có kiểm chứng, không bảo đảm ResNet18 tốt hơn mọi model khác trên hành vi.

## Đánh giá

Chỉ đánh giá validation; chưa mở test để chọn model/ngưỡng. Xem macro-F1 trung bình và độ lệch giữa seed, recall từng hành vi, từng người và tỷ lệ safe_drive bị phân loại nhầm. Tỷ lệ này là lỗi phân loại ảnh, không phải số cảnh báo nhầm mỗi giờ.

Safe_drive chiếm nhiều mẫu; không dùng accuracy tổng làm tiêu chí duy nhất. Các session có bối cảnh lái thật/diễn lại khác nhau, nên model có thể học nền xe hoặc bối cảnh thay vì động tác. Kết quả trên camera body DMD không tự bảo đảm hiệu quả trên webcam khác góc nhìn. Dữ liệu chuẩn bị và học ở đây không thay đổi gói Gaze đã khóa.
