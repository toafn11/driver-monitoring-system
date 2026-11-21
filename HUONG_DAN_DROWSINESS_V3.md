# Drowsiness v3: mắt mở/nhắm và ngáp

## Chạy trên Kaggle

1. Import file `kaggle_dmd_2_drowsiness_v3.ipynb` bằng Upload Notebook vào notebook mới.
2. Add Input dataset cũ `dmd_2_drowsiness_face_v1`. Không cần upload lại ảnh, không cần kết quả v2, NTHU hoặc Face Landmarker.
3. Chọn GPU T4 và Internet On (tải trọng số ImageNet). Code dùng một GPU, không tự dùng đồng thời hai T4.
4. Giữ mặc định 3 seed, tối đa 20 epoch, dừng sớm sau 5 epoch không cải thiện; Save Version → Save & Run All.
5. Tải ZIP `drowsiness_stable_v3_*.zip` trong Output và gửi lại để kiểm tra. Không chạy test ở bước này.

## Thay đổi và giới hạn

- Model ResNet18 hai đầu ra: eyes=[close,open], yawn=[no_yawn,yawning_with_hand,yawning_without_hand]. Khởi tạo ImageNet, không nạp checkpoint bốn lớp v2.
- Nhãn mắt gốc: close=0 → 0; open=2 → 1; closing=1, opening=3, thiếu=-1 → -1. Nhãn -1 không tham gia loss/metric mắt; ảnh vẫn dùng học ngáp khi nhãn ngáp hợp lệ.
- Giữ split theo người, crop, các nhãn ngáp và dữ liệu gốc. Không sửa dataset đầu vào.
- Sampler cân bằng ba nhóm close/open/masked và cân bằng người trong mỗi nhóm. Nhóm masked phục vụ nhánh ngáp; không phải lớp thứ ba của đầu ra mắt.
- Chọn checkpoint bằng trung bình macro-F1 mắt hai lớp và ngáp ba lớp trên validation; chọn seed cũng theo chỉ số này. Không dùng test để chọn.
- Ảnh mắt có nhãn rõ: train 12.726 (1.760 close, 10.966 open), validation 3.886 (562 close, 3.324 open). Các ảnh còn lại vẫn có thể học ngáp.
- Macro-F1 hai lớp KHÔNG so trực tiếp với macro-F1 bốn lớp v2. Muốn so cùng nhiệm vụ phải đánh giá cùng tập nhãn rõ và khai báo quy tắc quy đổi trước.
- Không suy ra hướng chuyển động mí mắt từ v3. Không gọi xác suất close là xác suất buồn ngủ; PERCLOS/cảnh báo cần chính sách theo thời gian và xử lý frame không chắc chắn.
- Đây là thí nghiệm cải thiện, chưa có kết quả chứng minh tốt hơn v2. Tập test chưa chạy.

## Kiểm tra crop trước khi train

Đã xem 18 ảnh validation, chia đều ba người và hai nhãn rõ, lấy tại các vị trí 20/50/80% trong từng nhóm. Mặt và mắt nằm trong crop; các mẫu mở/nhắm phù hợp quan sát. Người 29 có kính phản chiếu che vùng mắt, là một khó khăn có thể góp phần gây lỗi, chưa chứng minh là nguyên nhân duy nhất. Không sửa nhãn hoặc loại người này. Đây là kiểm tra mẫu, không phải xác minh toàn bộ annotation.

Ảnh kiểm tra: `reports/drowsiness_stable_crop_review.jpg`.
