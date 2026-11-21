# Train State Farm trên Kaggle

1. Import file `kaggle_06_statefarm.ipynb` vào notebook Kaggle mới.
2. Add Input: dữ liệu cuộc thi State Farm đã chấp nhận điều khoản. Cần có `driver_imgs_list.csv` và thư mục ảnh `imgs/train/c0` đến `c9` đã giải nén.
3. Chọn GPU T4 ×2, bật Internet để tải pretrained ImageNet. Notebook baseline chỉ sử dụng một GPU.
4. Chọn Save Version → Save & Run All. Không dùng notebook GRU/RLDD cho dữ liệu này.
5. Chờ log `COMPLETE`. Trong Output tải `statefarm_<thời gian>.zip` và gửi lại để kiểm tra kết quả trước khi tích hợp webcam.

ZIP chứa best.pt, config.json, split_manifest.csv, history.json, validation.json, validation_predictions.npz và complete.json. Không chứa ảnh gốc.

Mô hình: MobileNetV3 Small, 10 lớp hành vi; 2 epoch đầu chỉ học classifier, sau đó fine-tune toàn model, tối đa 20 epoch và early stopping. Checkpoint chọn theo validation macro-F1. Giữ nguyên ảnh toàn cảnh, không lật ngang vì nhãn có trái/phải.

Chia theo tài xế, khoảng 70/15/15 train/validation/holdout với seed cố định. Holdout không được chạy trong notebook này; dữ liệu test không nhãn của cuộc thi cũng không được sử dụng. Không thay seed để săn kết quả đẹp. Model này nhận diện hành vi từ ảnh, chưa học thời lượng mất tập trung và chưa được xác nhận trên webcam của dự án.

Nếu hết bộ nhớ GPU: giảm BATCH_SIZE từ 64 xuống 32, chạy lại toàn notebook. Nếu lỗi worker: đặt WORKERS=0. Nếu thiếu trọng số pretrained: kiểm tra Internet On. Không cài lại torch/torchvision trong môi trường Kaggle nếu chưa có lỗi cần xử lý cụ thể.

Kiểm tra tại máy phát triển: đã parse cú pháp tất cả cell; chưa chạy huấn luyện vì môi trường local thiếu torchvision và pandas. Cần xác nhận lần chạy thật trên Kaggle.

Nguồn: https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data

Model: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html
