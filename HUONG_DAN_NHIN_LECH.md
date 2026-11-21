# Module nhìn lệch và cảnh báo

Chạy từ D:\hard\driver_monitoring:

```powershell
.\.venv-review\Scripts\python.exe -m demo.live_locked20 --distraction-only
```

Bỏ --distraction-only để hiển thị đồng thời GRU buồn ngủ đã khóa. Hai nhánh độc lập; GRU không phủ quyết cảnh báo nhìn lệch. Bản này chỉ phát âm thanh cho nhánh nhìn lệch.

1. Giữ camera cố định, ngồi đúng vị trí; nhìn vị trí phía trước đã xác định (hướng đường giả lập), không nhất thiết nhìn thẳng vào ống kính. Giữ đầu ổn định5giây. Tự động từ CALIBRATING sang NORMAL khi đủ mẫu ổn định. Hệ thống không tự biết bạn đang nhìn đúng hướng: phải thực hiện bước này đúng.
2. Liếc bên ngắn: PENDING rồi NORMAL, chưa phát tiếng.
3. Lệch ngang ≥30độ hoặc dọc ≥20độ tương đối trong2giây liên tục: WARNING, một tiếng beep nếu hết cooldown. Đây là ngưỡng thử nghiệm; không phải tiêu chuẩn an toàn.
4. Quay lại trong vùng nhỏ hơn (70% ngưỡng vào) và giữ0,5giây: trở NORMAL.
5. Mất mặt/pose không hữu hạn hoặc gián đoạn >0,25giây: UNKNOWN; xóa bộ đếm sự kiện hiện tại, không cộng thời gian chưa quan sát.
6. Nhấn R hiệu chỉnh lại khi đổi chỗ ngồi/camera; Q thoát. Không cảnh báo thêm trong cùng một sự kiện kéo dài; sự kiện mới có cooldown5giây.

Chỉnh tham số để thí nghiệm trên validation mới:
```powershell
.\.venv-review\Scripts\python.exe -m demo.live_locked20 --distraction-only --yaw-deg 30 --pitch-deg 20 --away-seconds 2
```

--no-sound tắt tiếng; --camera 1 chọn camera khác; --seconds 30 giới hạn thời gian. Log JSONL tự tạo trong reports/live_events_*.jsonl, chứa thay đổi trạng thái, thời gian, góc tương đối và yêu cầu phát cảnh báo; không ghi ảnh/video. Timestamp log là thời điểm phần mềm yêu cầu cảnh báo, chưa đo onset âm thanh vật lý. Không ghi đè log cũ.

Giới hạn: đo hướng đầu, chưa đo gaze độc lập/điện thoại hoặc mất tập trung nhận thức. Nhìn gương ngắn được xử lý qua thời lượng; không có nhận biết gương thật. Không diễn giải NORMAL là chắc chắn tập trung. Chưa có validation hành vi nhìn lệch: cần thu kịch bản có nhãn người/phiên/onset-offset và đo eventF1, cảnh báo sai/giờ, latency. Không chỉnh checkpoint/ngưỡng buồn ngủ hoặc test RLDD.

Kiểm thử tự động:
```powershell
.\.venv-review\Scripts\python.exe -m unittest tests.test_distraction_monitor
```
12 ca: calibration, liếc ngắn/dài, pitch, mất mặt, gián đoạn, hysteresis/recovery, timestamp, NaN, reset, calibration không ổn định, cooldown, tham số không hợp lệ.
