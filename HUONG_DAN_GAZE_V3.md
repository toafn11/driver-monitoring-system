# Train Gaze v3: mặt và vùng mắt

## File cần dùng

- Dataset: `E:\dmd_prepared\dmd_1_gaze_faceeyes_v1.zip` (252.787.560 byte, khoảng 253 MB).
- Notebook: `D:\hard\driver_monitoring\kaggle_dmd_1_gaze_v3.ipynb`.

## Thao tác

1. Upload ZIP dataset mới lên Kaggle, để **Private**, ví dụ đặt tên `dmd-gaze-faceeyes-v1`.
2. Tạo notebook mới và Import Notebook từ file v3 trên máy.
3. Chỉ attach dataset mặt + mắt mới. Gỡ dataset crop-v1 nếu đã gắn; không cần raw video hoặc Face Landmarker.
4. Chọn GPU T4, Internet On. Giữ nguyên SEEDS=[42,43,44], EPOCHS=20, BATCH_SIZE=64.
5. Save Version → Save & Run All. Có 6 lượt chạy tuần tự, dùng một GPU.
6. Tải ZIP tổng `gaze_v3_<thời gian>.zip` và gửi lại. Không chỉ lấy best.pt riêng lẻ vì cần các kết quả validation để đối chiếu.

## Thay đổi và đối chứng

Mỗi ảnh PNG 448×224 có ảnh mặt 224×224 bên trái, vùng mắt 224×224 bên phải. Vùng mắt được lấy trực tiếp từ video gốc, không phóng to từ ảnh mặt nhỏ. Encoder ResNet18 dùng chung cho hai ảnh, ghép hai vector trước lớp phân loại 9 vùng nhìn. Không thêm nhánh head-pose trong lượt này.

Notebook chạy 3 seed ResNet18 chỉ dùng nửa ảnh mặt làm đối chứng, rồi 3 seed dùng cả mặt và mắt. Cùng nhãn, frame, split, cấu hình optimizer và chính sách BatchNorm. So sánh trên validation; tập test chưa được đánh giá. Cấu hình chỉ dùng mặt phải tái hiện gần kết quả v2 trước khi quy mức tăng cho vùng mắt; có thể có sai khác số học giữa môi trường GPU.

Tất cả 2.435 ảnh mặt có pixel bằng đúng ảnh crop-v1 đã giải mã; nhãn/frame/split không đổi. 82 mẫu thiếu mắt (train 37, val 30, test 15) giữ tile đen, vector nhánh mắt được đặt bằng 0. Không loại mẫu khó. Việc tạo ảnh test là chuẩn bị đầu vào, không đọc kết quả dự đoán test để điều chỉnh mô hình.

Kiểm tra ảnh lỗi validation cho thấy 37 trường hợp front_right→infotainment thuộc người 5 (16) và 29 (21). Không thay nhãn dựa trên dự đoán. Ảnh mẫu cho thấy vùng mắt có thông tin bổ sung, nhưng chưa chứng minh sẽ nâng điểm.

## Cách quyết định sau lượt này

Đối chiếu trung bình 3 seed, macro-F1 từng người, recall front_right/infotainment/right_mirror và các lớp khác. Mốc trước: ResNet18 seed42 F1 68,88%, trung bình ba seed 62,96%. Không chọn theo accuracy tổng hoặc một seed thuận lợi duy nhất. comparison.json chỉ ghi ứng viên theo validation, không tự phê duyệt triển khai.

Nếu cải thiện đạt yêu cầu, khóa checkpoint và cách tiền xử lý rồi mới đánh giá test. Webcam phải dùng đúng crop mặt/vùng mắt và chính sách mất mắt này; không dùng model v3 với ảnh toàn khung hoặc chỉ ảnh mặt.

## Đã kiểm tra local

11 kiểm thử đạt: hình học crop, mask mắt thiếu, gradient, luồng train/evaluate/checkpoint trên CPU với encoder nhỏ, ngăn dùng sai layout, không đọc ảnh test, các kiểm tra pipeline và ZIP. Đã kiểm tra toàn bộ ảnh/nhãn/frame/split, pixel mặt và xem mẫu ảnh validation. Chưa train backbone ResNet18 pretrained trên local; kết quả học thực tế phải chờ Kaggle.
