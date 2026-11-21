# Train lại DMD Gaze với ảnh crop mặt

## File đã chuẩn bị

- Dataset: `E:\dmd_prepared\dmd_1_gaze_facecrop_v1.zip` (29.654.437 byte).
- Notebook: `D:\hard\driver_monitoring\kaggle_dmd_1_gaze.ipynb`.
- 2.435 ảnh: train 1.379, validation 449, test 607. Giữ nguyên người, frame, nhãn và split của lượt trước.
- Ảnh crop từ video gốc bằng Face Landmarker, vùng vuông rộng 1,4 lần khung mặt, resize 224. Không lật ảnh.
- 82 ảnh không phát hiện mặt được giữ toàn khung: train 37, validation 30, test 15. Đây là giới hạn cần theo dõi, đặc biệt khi quay đầu mạnh; không loại mẫu khó để làm đẹp kết quả.
- Đã kiểm tra toàn bộ ảnh đọc được, nhãn/frame/split không đổi, hash manifest và cấu trúc ZIP hợp lệ.

## Thao tác trên Kaggle

1. Upload ZIP trên thành một dataset **Private** mới, ví dụ `dmd-gaze-facecrop-v1`.
2. Mở notebook Gaze hiện tại hoặc import notebook nêu trên. Gỡ dataset Gaze cũ khỏi Input, thêm dataset crop mới. Chỉ gắn một dataset Gaze để bộ tìm dữ liệu không bị trùng.
3. Chọn GPU T4, bật Internet để tải trọng số ImageNet nếu cần. Không cần gắn video gốc hoặc Face Landmarker: ảnh đã xử lý ở máy local.
4. Giữ `EPOCHS = 20` và các cấu hình khác như lượt đầu để so sánh tác dụng của crop. Early stopping vẫn có thể kết thúc trước 20 epoch.
5. Restart session nếu đang dùng phiên cũ, rồi Save Version → Save & Run All.
6. Tải output ZIP của lượt train mới và gửi lại để so sánh validation. Giữ nguyên output lần trước làm baseline.

## Tiêu chí quyết định tiếp theo

Baseline: validation macro-F1 0,3993; accuracy 0,4187; checkpoint tốt nhất epoch 12. Chưa đánh giá test.

So sánh macro-F1, recall từng vùng và kết quả từng người; chú ý right_mirror, front_right và người 13/29. Chưa thể hứa crop sẽ cải thiện trước khi có kết quả. Chưa dùng test để chọn cấu hình hay ngưỡng.

Nếu crop cải thiện ổn định, tiếp tục chọn cách cảnh báo và ngưỡng trên validation, sau đó khóa cấu hình rồi đánh giá test. Khi nối webcam phải dùng cùng cách crop và xử lý trường hợp mất mặt. Model này phân loại vùng nhìn; nhìn gương thoáng qua không tự động đồng nghĩa với mất tập trung cần cảnh báo.
