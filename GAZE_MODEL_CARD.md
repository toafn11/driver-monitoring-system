# Gaze v3 — gói model đã khóa, bản 1

## Trạng thái

ResNet18 encoder chung cho mặt và vùng mắt; 9 lớp. Seed 43, epoch 7, chọn bằng validation macro-F1 trước khi mở test. Giữ nguyên trọng số, không lượng tử hóa hoặc train thêm. Gói dùng cho nghiên cứu/thử nghiệm; chưa có chính sách cảnh báo hoặc kiểm thử webcam.

## Kết quả

| Tập | Số ảnh | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Validation | 449 | 79,56% | 80,62% |
| Test | 607 | 84,22% | 84,84% |

Test gồm người 7, 23, 36, tách khỏi train và validation. Recall test front_right 56,06%, left_mirror 66,10%. Người 36 có recall 0% ở front_right và left. Các frame cùng video có tương quan; 607 ảnh không tương đương 607 người độc lập. Chỉ số chưa mô tả số lần cảnh báo nhầm/giờ hoặc độ trễ. Không dùng test này để tiếp tục chọn seed/ngưỡng.

## Đầu vào và đầu ra

Ảnh RGB uint8 448×224: mặt 224×224 bên trái, vùng mắt 224×224 bên phải. Chuẩn hóa ImageNet mean/std trong config.json. Thiếu mắt dùng tile đen và vector mắt bằng 0. Mất mặt giữ toàn khung cho nhánh mặt theo pipeline train, nhưng ứng dụng cần xem face_available và không coi kết quả mất mặt là đáng tin cậy.

Thứ tự lớp: center_mirror, front, front_right, infotainment, left, left_mirror, right, right_mirror, steering_wheel.

Đầu ra gồm nhãn argmax và 9 softmax score. Score chưa được hiệu chuẩn thành xác suất đúng; không có ngưỡng cảnh báo. Nhìn gương không mặc nhiên là mất tập trung nguy hiểm.

## Chạy độc lập

Giải nén gói, mở terminal tại thư mục có best.pt. Dùng Python và môi trường PyTorch phù hợp CPU hoặc CUDA; xem requirements.txt. Không cần torchvision, repo dự án, Kaggle hay tải trọng số ImageNet khi suy luận.

Với ảnh cặp đã chuẩn bị:

```powershell
python gaze_runtime.py --pair "duong_dan_anh_cap.png" --device cpu --output prediction.json
```

Với ảnh RGB gốc (cần OpenCV và MediaPipe):

```powershell
python predict_raw.py --image "duong_dan_anh_goc.jpg" --device cpu --save-pair pair.png
```

API: `GazePredictor().predict(rgb_pair)`; tái sử dụng một instance cho nhiều ảnh. Tiền xử lý: `PairPreprocessor.process(rgb)` trả ảnh cặp và trạng thái mặt/mắt; đóng instance sau khi dùng. Không lật ngang ảnh vì sẽ thay ý nghĩa trái/phải.

GazePreprocessor crop theo landmark như train, resize/letterbox, mô phỏng JPEG quality 90 của nhánh mặt trước khi ghép mắt. Khác phiên bản thư viện hoặc ảnh đã bị resize/nén có thể làm đầu vào khác. Gói kèm đúng face_landmarker.task và kiểm tra hash.

## Tính toàn vẹn và tái lập

best.pt SHA256: 9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717. Runtime kiểm tra hash trước khi nạp với weights_only=True và strict=True. SHA256SUMS.json liệt kê hash các file; đây là kiểm tra hỏng/thay đổi file, không phải chữ ký số.

config.json và gaze_lock.json giữ cấu hình lựa chọn; validation.json, test_report.json giữ kết quả; runtime_verification.json ghi đối chiếu runtime độc lập với dự đoán Kaggle trên validation và benchmark CPU. Benchmark loại trừ đọc file và tiền xử lý ảnh gốc; chưa benchmark GPU hoặc webcam. Không suy rộng thành FPS toàn hệ thống.

Model được học từ DMD; lưu ý điều kiện sử dụng DMD và Face Landmarker khi phân phối/ứng dụng. Gói không chứa video hoặc ảnh DMD. Không mặc định gói này được cấp phép thương mại hoặc cho phép công khai mọi thành phần.
