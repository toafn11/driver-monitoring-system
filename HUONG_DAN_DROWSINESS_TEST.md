# Chốt Drowsiness v3 và chạy test

Đã khóa seed 43, epoch 6 theo trung bình macro-F1 validation của hai nhánh (0.944753843684944).
Checkpoint SHA256: 01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f.
Quy tắc: argmax riêng cho mắt close/open và ngáp ba lớp. Không tối ưu ngưỡng trên test. Chưa khóa chính sách cảnh báo theo thời gian.

1. Upload exports/drowsiness_v3_locked_seed43.zip thành dataset Kaggle Private mới, tên drowsiness-v3-locked-seed43. Đợi xử lý xong.
2. Import kaggle_dmd_2_drowsiness_test.ipynb vào notebook mới.
3. Attach đúng hai Input: dataset ảnh dmd_2_drowsiness_face_v1 đã dùng train và dataset checkpoint vừa tạo. Không attach các gói checkpoint cũ khác.
4. Chọn GPU T4. Internet không bắt buộc; model không tải trọng số từ mạng.
5. Save Version → Save & Run All. Đây là suy luận test, không train lại.
6. Tải drowsiness_final_test_*.zip trong Output và gửi lại. Không dùng điểm test để đổi seed, epoch hoặc ngưỡng.

Test có 7629 ảnh người 7,23,36. Nhãn mắt opening/closing/thiếu được mask khỏi metric mắt; nhãn ngáp hợp lệ vẫn đánh giá. Vì vậy số mẫu nhánh mắt nhỏ hơn tổng số ảnh. Kết quả không đại diện cho recall buồn ngủ sinh lý hoặc tỷ lệ báo nhầm/giờ.

Kiểm thử cục bộ: hai bài kiểm thử evaluator đạt; kiểm tra split/số mẫu, mask nhãn chuyển tiếp, chỉ đọc ảnh test, và từ chối checkpoint sai hash. Chưa chạy test thật tại máy này.
