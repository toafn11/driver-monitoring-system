# Chuẩn bị và train DMD phần 1, 2, 3

## Ba chương trình

| Phần | Dữ liệu gốc | Chương trình chuẩn bị | Notebook Kaggle | Model học |
|---|---|---|---|---|
| 1 | E:\dataset\1\dmd | PREPARE_DMD_1.cmd | kaggle_dmd_1_gaze.ipynb | 9 vùng nhìn, bỏ not_valid |
| 2 | E:\dataset\2\dmd | PREPARE_DMD_2.cmd | kaggle_dmd_2_drowsiness.ipynb | Trạng thái mắt và ngáp, hai đầu ra riêng |
| 3 | E:\dataset\3\dmd | PREPARE_DMD_3.cmd | kaggle_dmd_3_distraction.ipynb | Hành vi có nhãn trong JSON, bỏ Unclassified |

Đây là ba model ảnh MobileNetV3 Small độc lập, pretrained ImageNet. Chưa phải mạng chuỗi video hoặc model hợp nhất cảnh báo. Model phần 2 học dấu hiệu mắt/ngáp diễn lại, không thay thế ngay GRU buồn ngủ RLDD. Model phần 3 nhận diện hành vi, không mặc định mọi hành vi khác Safe Driving đều cần cảnh báo. Không có ưu tiên riêng radio.

## Bước 1 — Chờ dữ liệu phần tương ứng tải và giải nén hoàn tất

Kiểm tra E:\dataset\download_dmd.log. Không chạy prepare trên video đang tải/giải nén. Riêng các file Gaze 1–4 đã tải trước sẽ được downloader kiểm tra archive còn có và giải nén ở cuối hàng đợi; vì vậy có thể phải đợi toàn bộ hàng đợi nếu một người của phần 1 vẫn thiếu.

Trước trích ảnh, chương trình kiểm kê toàn bộ JSON, camera, nhãn và tài xế. Nếu thiếu người dự kiến, video, metadata đồng bộ hoặc schema không hỗ trợ, chương trình dừng và ghi audit.json. Không tự bỏ file lỗi để tạo dataset thiếu mà không báo.

## Bước 2 — Tạo dữ liệu nhỏ trên laptop

Trong thư mục D:\hard\driver_monitoring, nhấp đúp PREPARE_DMD_1.cmd, sau khi xong mới chạy 2 rồi 3 nếu muốn hạn chế tải ổ đĩa. Có thể chạy mỗi phần khi phần đó đầy đủ, không cần đợi phần khác nếu đã đủ file.

Mỗi chương trình tạo thư mục riêng có thời gian trong E:\dmd_prepared và ZIP tương ứng. Trong đó gồm images, samples.csv, metadata.json, audit.json và READY. Upload đúng toàn bộ thư mục hoặc ZIP, không chỉ ảnh. Không upload các script/manifest có link email riêng.

- Phần 1/3: lấy mẫu 2 FPS; phần 2: 10 FPS để giữ nhiều trạng thái mắt chuyển tiếp hơn.
- Ảnh giữ toàn khung hình, giảm về 224×224 có padding đen; không lật ngang.
- Face RGB dùng cho 1/2; Body RGB dùng cho 3. Không dùng mosaic làm ảnh train.
- Chương trình đọc tuần tự video và áp dụng frame_shift theo camera bắt đầu sớm nhất. Khoảng annotation bao gồm cả frame cuối.
- Nhãn mắt undefined và nhãn không xác định bị loại khỏi loss. Hai tầng mắt/ngáp không bị gộp thành một lớp.
- no_yawn chỉ suy ra tại frame có nhãn mắt hợp lệ, không che khuất và không có sự kiện ngáp. Cách này dựa trên tính đầy đủ của tầng annotation ngáp; phải xem ảnh/nhãn mẫu trong audit trước khi tin kết quả.

Không chạy chuẩn bị lại nếu đã có ZIP hoàn chỉnh. Chạy lại tạo phiên mới để tránh ghi đè; không có resume prepare trong bản đầu. Nếu lỗi, đọc audit của phiên đó trước khi chạy lại. Archive video gốc được giữ nguyên. ZIP ảnh và thư mục ảnh chiếm dung lượng riêng.

Nếu không muốn tạo ZIP, chạy từ PowerShell tại thư mục dự án:

```powershell
.\.venv-review\Scripts\python.exe prepare_dmd.py --part 1
```

Thay 1 bằng 2 hoặc 3. Cách này chỉ tạo thư mục, có thể upload thư mục lên Kaggle theo giao diện hỗ trợ.

## Bước 3 — Upload dữ liệu đã chuẩn bị

Tạo dataset Kaggle riêng tư cho mỗi phần, ví dụ dmd-gaze-prepared, dmd-drowsiness-prepared, dmd-distraction-prepared. Chỉ dùng lưu trữ cloud theo điều khoản DMD; không công khai ảnh/frame đã biến đổi. Sau upload, metadata.json và READY phải ở cùng thư mục với samples.csv và images.

## Bước 4 — Train trên Kaggle

Import notebook đúng phần, Add Input đúng MỘT dataset đã chuẩn bị của phần đó, chọn GPU T4 ×2 và Internet On. Không cần gắn raw DMD, Face Landmarker, RLDD hoặc State Farm. Bản baseline chỉ dùng một GPU; T4 thứ hai không sử dụng.

Giữ EPOCHS=20, BATCH_SIZE=64, WORKERS=2, SEED=42 cho lượt đầu. Save Version → Save & Run All.

Hai epoch đầu chỉ học các đầu phân loại; sau đó fine-tune backbone. Lấy mẫu cân bằng theo lớp chính và người trong train, loss có mask cho nhãn thiếu, early stopping sau 5 epoch fine-tune không cải thiện. Lựa chọn checkpoint bằng trung bình macro-F1 validation của các đầu ra. Không dùng tập test để chọn checkpoint.

Nếu GPU hết bộ nhớ giảm BATCH_SIZE=32. Nếu lỗi DataLoader worker đặt WORKERS=0. Thiếu trọng số pretrained thì kiểm tra Internet. Không pip thay torch/torchvision tùy tiện. Nếu báo thiếu lớp trong train/validation, gửi audit/metadata; không đổi seed hoặc nhập test vào train để vượt lỗi.

## Chia tài xế dùng chung cả ba phần

- Train: 1, 6, 9, 10, 14, 28, 33, 37.
- Validation: 5, 13, 29.
- Test: 7, 23, 36.

Phần 2 không có file người 28 trong email hiện tại. Mọi session/lần quay/camera của một người ở cùng split. Đây là split nghiên cứu của dự án, không tuyên bố là benchmark split chính thức. Với số người ít, cần xem số liệu từng người, không chỉ accuracy tổng.

## Bước 5 — Gửi kết quả

Khi hiện TRAIN COMPLETE, tải ZIP output dmd_<phần>_<thời gian>.zip. Bao gồm best.pt, config.json, split_subjects.json, history.json, validation.json, validation_predictions.npz, complete.json. Gửi cả ba ZIP hoặc gửi từng phần khi xong.

Chưa có ngưỡng cảnh báo khóa và chưa đánh giá test. Bước sau là phân tích validation, chọn điều kiện cảnh báo theo thời gian, đánh giá test sau khi khóa và kiểm tra webcam. Camera Face của DMD khác crop mặt từ webcam toàn cảnh; cần kiểm tra sự khác biệt này trước khi triển khai.

## Chương trình dòng lệnh và kiểm thử

Trainer dùng chung: training/dmd_train.py. Ba entrypoint riêng có thể chạy tại thư mục dự án:

```text
python -m training.train_dmd_1_gaze --data <prepared-folder> --output <new-run-folder>
python -m training.train_dmd_2_drowsiness --data <prepared-folder> --output <new-run-folder>
python -m training.train_dmd_3_distraction --data <prepared-folder> --output <new-run-folder>
```

Notebook nhúng mã trainer, không phụ thuộc revision GitHub. tools/build_dmd_notebooks.py tái tạo notebook từ source để không lệch phiên bản.

Đã kiểm tra nhãn/đồng bộ, nhãn không xác định, chia theo người và một vòng train CPU bằng backbone nhỏ dùng riêng cho smoke test; đã trích thử video thật Gaze và Drowsiness. Chưa chạy đầy đủ MobileNetV3 trên GPU Kaggle tại máy phát triển (thiếu torchvision local). Phần Distraction cần xác minh trên file thật khi tải xong; parser đọc nhãn driver_actions từ OpenLABEL, không đoán tên nhãn từ tên file.
