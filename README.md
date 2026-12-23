# Driver Monitoring System — THS2026-77

> Cập nhật lưu trữ 21/11/2026: repo này giữ toàn bộ mã nghiên cứu, notebook và báo cáo lịch sử đã có trên máy. Bản demo hiện hành nằm ở [driver-monitoring-results](https://github.com/toafn11/driver-monitoring-results). Xem [bản đồ quá trình và cách khôi phục](PROJECT_PROGRESS_ARCHIVE_20261121.md). Nội dung pipeline ngày 03/10 phía dưới là mốc lịch sử, không phải mô tả phiên bản cuối.
>
> Bổ sung 19/12/2026: [so sánh ResNet18, MobileNetV2, YOLOv8n-cls](NHAT_KY_SO_SANH_KIEN_TRUC_20261219.md) và [nén mô hình INT8, cắt tỉa](NHAT_KY_NEN_MO_HINH_20261219.md).

Hệ thống nghiên cứu nhận diện dấu hiệu buồn ngủ và nhìn lệch kéo dài trong môi trường mô phỏng. Chưa được xác nhận phù hợp cho cảnh báo an toàn khi lái xe thật. Cập nhật 03/10/2026.

## Pipeline hiện hành
- Buồn ngủ: MediaPipe camera-v2 → geometric20-v2 → GRU12 regularized, checkpoint đã khóa; threshold 0,45. Test macro-F1 61,96%, recall 70,99%; còn báo nhầm cao.
- Nhìn lệch: calibration + head-pose/time + hysteresis/cooldown + UNKNOWN. Có unit tests và công cụ thu/đánh giá; chưa có pilot người thật đã rà nhãn.
- Điện thoại: chưa triển khai/kiểm chứng.

```powershell
.\.venv-review\Scripts\python.exe -m demo.live_locked20 --distraction-only
```
Bỏ --distraction-only để hiển thị GRU nếu đã có checkpoint/lock và Face Landmarker local. R hiệu chỉnh lại, Q thoát. Không đưa artifact riêng lên Git nếu chưa được phép.

## Tài liệu làm việc
- [Đánh giá và kế hoạch03–04/10](DANH_GIA_VA_KE_HOACH_2_NGAY_20261003.md)
- [Khung báo cáo](report/BAO_CAO_KHUNG.md)
- [Thu/gán nhãn/quét ngưỡng nhìn lệch](HUONG_DAN_DU_LIEU_NHIN_LECH.md)
- [Demo nhìn lệch](HUONG_DAN_NHIN_LECH.md)
- [Kết quả model/ngưỡng đã khóa](BAO_CAO_KHOA_MODEL_20261002.md)

## Kiểm tra
```powershell
.\.venv-review\Scripts\python.exe -m unittest discover -s tests
.\.venv-review\Scripts\python.exe -m training.distraction_readiness --output reports/readiness_new.json
```
Các unit tests không phải số liệu độ chính xác nhận diện. Chưa có dữ liệu thì readiness báo chưa sẵn sàng.

## Thư mục chính
core/:feature/head pose/head-away/âm thanh. models/temporal20.py:GRU/LSTM phiên bản mới. training/:chuẩn bị/train/khóa ngưỡng/replay/benchmark. demo/live_locked20.py:demo hiện hành. collect_distraction.py:thu có nhãn người quan sát. tests/:kiểm thử. reports/:kết quả thực nghiệm. report/:bản thảo báo cáo.

## Legacy
[README cũ](README_LEGACY.md) chỉ để tham khảo lịch sử. live_demo.py,train_lstm.py và các biểu đồ legacy không thay cho kết quả pipeline mới; chưa xác minh nguồn dữ liệu của mọi biểu đồ cũ. Không trộn feature schema/checkpoint, không diễn giải score thủ công là xác suất tập trung.
