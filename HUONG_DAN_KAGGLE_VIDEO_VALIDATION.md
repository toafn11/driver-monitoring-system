# Tự kiểm tra video validation trên Kaggle

## 1. Đóng gói dữ liệu tại laptop, chỉ làm một lần

Mở PowerShell tại D:\hard\driver_monitoring:

```powershell
.\.venv-review\Scripts\python.exe -m tools.export_dmd_validation --root "E:\dataset" --output "exports\dmd_validation_v1.zip"
```

Cần video gốc + annotation đã giải nén dưới E:\dataset\1\dmd, 2\dmd, 3\dmd. Script chỉ đóng gói người 5,13,29, camera face cho gaze/drowsiness và body cho distraction. Giữ nguyên video, đặt tên file an toàn để upload Kaggle; cập nhật URI annotation tương ứng, giữ độ lệch frame. In tiến độ từng video. Không nén lại video nên có thể mất dung lượng đáng kể; cần đủ chỗ cho ZIP. Nếu lỗi giữa chừng, ZIP chưa có validation_manifest.json và không được dùng; chạy lại với tên output mới sau khi sửa lỗi.

Không cần gửi hoặc upload video của người train/test. Script không đọc nội dung giải mã video test; inventory có thể đọc metadata annotation để chọn validation.

## 2. Kaggle Input

Upload hai ZIP thành hai dataset **Private** và đợi xử lý xong:

- exports/dmd_validation_v1.zip (vừa tạo).
- exports/driver_system_v1.zip (gói ba checkpoint đã có).

Không dùng dataset ảnh crop đã train thay cho video gốc. Không đổi nội dung các video/annotation trong ZIP sau khi tạo vì có kiểm tra SHA256.

## 3. Notebook

Import kaggle_dmd_video_validation.ipynb. Attach hai dataset trên. GPU T4, Internet On để cài MediaPipe nếu môi trường thiếu. Notebook tự chứa code cập nhật, không phụ thuộc GitHub main. Không tải lại trọng số model.

- Lần đầu giữ RUN_VALIDATION=False, chạy để audit.
- Khi hiện AUDIT PASSED, đổi RUN_VALIDATION=True rồi Save Version → Save & Run All.
- Giữ SAMPLE_FPS=10. Notebook dùng một GPU; MediaPipe chạy CPU.
- Tải dmd_video_validation_*.zip trong Output và gửi lại.

Notebook đọc toàn bộ video để kiểm tra hash, nên audit có thể lâu. Khi inference, có log số video đã xử lý. Không thể hứa thời gian chạy trước khi biết tổng thời lượng video.

## 4. Báo cáo và cách hiểu

report.json tổng hợp từng video/người; progress.json lưu các video đã hoàn thành; JSONL lưu timestamp, frame gốc/frame annotation, nhãn thật, dự đoán, tín hiệu và sự kiện. COMPLETE.json chỉ được tạo khi toàn bộ chạy thành công.

- Frame metrics: accuracy/macro-F1 có tính dự đoán thiếu là lỗi; coverage riêng. Cột cuối confusion matrix là không có dự đoán. Mắt chỉ tính nhãn rõ close/open; ngáp được đánh giá riêng.
- Event recall/delay: sự kiện tham chiếu được suy ra từ hành vi theo **cùng thời lượng chính sách cố định**. Đây là phép kiểm tra nhất quán hành vi, không phải nhãn nguy hiểm do người đánh giá độc lập.
- false_starts_per_negative_hour: số lần bắt đầu cảnh báo trên frame có nhãn âm / thời gian âm có annotation. Không đồng nghĩa tỷ lệ báo nhầm trong lái xe thực tế. Cần đọc kèm số giây âm; mẫu rất ngắn không đáng tin.
- Không tự tìm/ngầm chọn ngưỡng. Chính sách vẫn experimental. Không dùng người 7,23,36. Không tuyên bố đây là đánh giá tổng hợp đồng bộ ba camera: mỗi phần chạy nhánh riêng theo góc quay thích hợp.
- Video phải là bản DMD RGB đồng bộ khoảng 29.76 FPS. Script dừng nếu sai FPS, timestamp, hash hoặc thiếu camera/annotation/người validation.

Sau khi có kết quả mới quyết định bước hiệu chỉnh trên validation; không cần train lại để chạy notebook này.
