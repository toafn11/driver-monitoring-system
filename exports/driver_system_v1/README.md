# Hệ thống video ba model đã khóa

Gaze seed43 epoch7, Drowsiness seed43 epoch6, Distraction seed43 epoch8. Không train lại, không thay thế demo/webcam cũ.

## Chạy tại dự án

Trong PowerShell, mở D:\hard\driver_monitoring rồi chạy (thay đường dẫn video thực):

```powershell
.\.venv-review\Scripts\python.exe -m driver_system.video --video "D:\video\tai_xe.mp4" --output "reports\video_run_01" --bundle "exports\driver_system_v1"
```

Nếu video thấy rõ thân trên và tay tài xế, thêm `--body-visible` để bật Distraction. Đây là xác nhận góc quay của người dùng, không phải hệ thống tự kiểm tra tay. Video chỉ thấy mặt: giữ mặc định, nhánh hành vi báo unknown. Không dùng ảnh đã lật gương vì nhãn trái/phải có hướng cố định. Camera DMD mặt và thân khác nhau; video một camera chưa được chứng minh tương đương hai góc đó.

Tùy chọn: `--device cuda` nếu PyTorch có CUDA; `--sample-fps 10`; `--max-samples 100` để kiểm tra ngắn. Dùng thư mục output mới mỗi lần. Không tự mở webcam hoặc phát âm thanh.

Gói di chuyển: giải nén exports/driver_system_v1.zip, mở terminal tại thư mục driver_system_v1, cài requirements.txt vào môi trường Python phù hợp rồi chạy `python -m driver_system.video --bundle . --video "VIDEO.mp4" --output "run01"`.

## Output

- predictions.jsonl: timestamp video, điểm từng lớp, trạng thái chất lượng, tín hiệu và cảnh báo.
- events.jsonl: thời điểm bắt đầu/kết thúc cảnh báo.
- summary.json: checkpoint, cấu hình chính sách, tốc độ và độ trễ xử lý. FAILED.json nếu chạy lỗi.

## Chính sách thử nghiệm, chưa hiệu chỉnh trên validation

Điểm softmax tối thiểu 0.70; mắt nhắm liên tục 1.5 giây; nhìn ngoài front liên tục 2 giây; hành vi ngoài safe_drive liên tục 2 giây. Không coi ngáp đơn lẻ là cảnh báo buồn ngủ; vẫn ghi dự đoán ngáp. Liếc gương được ghi là nhìn ngoài front; thời lượng và bối cảnh cần kiểm chứng trước sử dụng thực tế.

Các số này là giá trị khởi đầu cho kiểm thử kỹ thuật, KHÔNG phải ngưỡng tối ưu hoặc ngưỡng đã được đánh giá. Không lấy test để chỉnh chúng. Cần validation video có nhãn sự kiện và đoạn lái xe an toàn để chọn thời lượng, đo số báo nhầm/giờ và độ trễ phát hiện. Gaze validation ảnh rời chưa đủ để xác nhận chính sách thời gian.

Dự đoán thấp điểm hoặc mất mặt => unknown và xóa bộ đếm liên tục. Khoảng cách mẫu >0.6 giây cũng xóa bộ đếm; không nối cảnh báo qua đoạn không quan sát. Không phát lại sự kiện bắt đầu khi cảnh báo còn liên tục. Unknown không đồng nghĩa an toàn. Chỉ xử lý dự đoán mới, không giữ nhãn cũ cho frame mất mặt.

Tiền xử lý dùng chung một lượt MediaPipe cho mặt/mắt; khớp crop 1.4x, letterbox, JPEG90 ở mặt và thân, PNG-like eye tile ở Gaze. Gaze và Drowsiness không chạy khi không tìm được mặt; không áp dụng fallback toàn ảnh cho trường hợp này.

FPS trong summary là thông lượng offline; không phải FPS webcam đã kiểm thử. Độ trễ từng mẫu gồm tiền xử lý và ba nhánh được bật, không gồm giải mã video/ghi log. Wall time bao gồm tải model/giải mã/log. Chương trình dừng nếu timestamp không tăng; chưa phân biệt được hết video với lỗi giải mã giữa video. Không tự thay timestamp bằng FPS metadata.
