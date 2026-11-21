# Báo cáo model/ngưỡng đã khóa — 02/10/2026

## Quy trình
Giữ checkpoint regularized_gru12_seed43, epoch8. SHA256: 5ea76ae9fa2a6e6708db524cfba687719e028911257acfdd1ba6380031221b7f.
Quét ngưỡng validation 0,05–0,95 bước0,01; tối đa macro-F1, hòa thì ưu tiên recall buồn ngủ rồi gần0,5. Người dùng cho phép khóa và chạy test ngay thay vì chờ03/10. Lưu threshold_lock.json trước khi đọc test; không dùng test để chỉnh model/ngưỡng.

## Kết quả
| Tập | Ngưỡng | Macro-F1 | Recall buồn ngủ | Báo nhầm trên mẫu tỉnh |
|---|---:|---:|---:|---:|
| Validation | 0,45 |77,49%|81,93%|26,96%|
| Test |0,45|61,96%|70,99%|46,74%|

Test 15.226 cửa sổ, 12 người độc lập với train/validation. Confusion matrix (hàng nhãn thật ALERT/DROWSY, cột dự đoán): [[3934,3452],[2274,5566]]. Accuracy62,39%. F1 giảm15,53 điểm phần trăm từ validation xuống test. Validation đã dùng chọn nhiều cấu hình và ngưỡng nên có thể lạc quan.
Đây là chỉ số theo cửa sổ chồng lặp, không phải số lần báo động/giờ hay độ chính xác từng sự kiện. Không suy luận độ tin cậy thống kê bằng cách coi các cửa sổ độc lập. Chưa đo độ trễ end-to-end hoặc hiệu quả ngoài đời.

## Kết luận
Giữ nguyên artifact làm baseline nghiên cứu; chưa đưa vào cảnh báo thực tế. Ngưỡng khóa cho tái lập, không phải chứng nhận chất lượng. Bước nghiên cứu sau cần kiểm định theo người trên train/validation hoặc thu bộ đánh giá mới; không tiếp tục tối ưu theo test vừa mở.

## Webcam
Đã thêm demo/live_locked20.py: kiểm tra hash checkpoint, dùng 10FPS/40frame, MediaPipe IMAGE camera-v2, cùng feature builder, cập nhật phân loại mỗi giây, hiển thị thiếu dữ liệu khi mất mặt hoặc gián đoạn. Không ghi video.
Probe camera0 trong phiên này trả Camera opened: False; chưa xác minh vận hành webcam thật.

Chạy từ PowerShell:
```
cd D:\hard\driver_monitoring
.\.venv-review\Scripts\python.exe -m demo.live_locked20
```
Nếu camera khác: thêm --camera 1. Nhấn Q để thoát. Cần cấp quyền camera và đóng ứng dụng đang giữ camera. Model chỉ là bản thử nghiệm.

## Tệp
models/selected20/best.pt + threshold_lock.json là cặp artifact bắt buộc. reports/locked_test20 chứa báo cáo tổng, từng người và sweep validation. training/locked20.py tái lập chọn ngưỡng/test; không cần chạy test lại. Dữ liệu/model/báo cáo giữ local, chưa được phép upload GitHub sau chặn trước đó.

## Cập nhật kiểm tra webcam
Chạy ngoài sandbox mở được camera0. Phiên 30,03 giây: 295 mẫu,9,82FPS,0 khuôn mặt phát hiện,0 dự đoán,0 reset do gián đoạn; median xử lý7,53ms. Không lưu ảnh/video. Do chưa có face-valid, chưa xác minh phân loại live hoặc độ trễ GRU. Demo giữ INSUFFICIENT DATA. Đã thêm kiểm tra thời lượng cửa sổ3,5–4,3giây để không phân loại chuỗi quá chậm như chuỗi4giây. 14 test liên quan đều qua.
