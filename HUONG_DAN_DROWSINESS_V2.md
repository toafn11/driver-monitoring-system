# DMD phần 2: train mắt và ngáp

Đã chuẩn bị và xác minh **29.583 ảnh**, gồm **16.570 train, 5.384 validation, 7.629 test**. ZIP khoảng **359 MB**. Có 15 ảnh fallback toàn khung; một mẫu test thiếu nhãn mắt được mask, vẫn giữ nhãn ngáp. Toàn bộ ảnh đọc được và ZIP hợp lệ.

1. Upload Private file `E:\dmd_prepared\dmd_2_drowsiness_face_v1.zip` sau khi được xác nhận đã chuẩn bị xong.
2. Import `D:\hard\driver_monitoring\kaggle_dmd_2_drowsiness_v2.ipynb`.
3. Chỉ attach dataset phần 2 crop mặt. Không cần RLDD, Gaze model hoặc Face Landmarker trên Kaggle.
4. GPU T4, Internet On. Giữ 3 seed, 20 epoch tối đa, early stopping 5 epoch.
5. Save Version → Save & Run All.
6. Gửi ZIP tổng `drowsiness_face_...zip`.

Model có 2 head: eyes (close, closing, open, opening), yawn (no_yawn, yawning_with_hand, yawning_without_hand). Nhãn thiếu không đóng góp vào loss. Chọn model bằng trung bình macro-F1 hai head trên validation, đồng thời kiểm tra recall của close và các lớp ngáp. Test vẫn giữ lại.

Không đọc accuracy no_yawn cao thành hiệu quả phát hiện buồn ngủ. Dữ liệu mô tả hành vi mắt/ngáp diễn lại; mở/đóng mắt còn cần thông tin chuỗi để phân biệt tốt. Phiên này là baseline ảnh crop mặt, chưa phải model chuỗi mới.

Khi có kết quả train mới có thể chọn checkpoint, khóa rồi tạo notebook test riêng; chưa tự chốt ngưỡng cảnh báo.

Ảnh ở đầu/cuối đoạn ngáp có thể chưa thấy tay che hoặc miệng mở rõ; kiểm tra ảnh giữa sự kiện phù hợp nhãn. Giữ annotation gốc, không sửa nhãn theo dự đoán. Kết quả ảnh đơn cần được đọc với giới hạn nhãn theo khoảng thời gian này.
