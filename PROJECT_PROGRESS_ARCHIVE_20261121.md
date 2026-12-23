# Lưu trữ quá trình nghiên cứu đến 21/11/2026

Repo này được giữ private tại thời điểm lưu trữ và hiện đã công khai. Repo demo công khai: https://github.com/toafn11/driver-monitoring-results, bản mới nhất đã kiểm tra khi lưu trữ là `68b2b40`.

Đây là snapshot các file còn trên máy, không phải bản chép toàn bộ cuộc trò chuyện. Các mốc trong tên file là ngày của tài liệu; commit lưu trữ được tạo hôm nay, không giả lập lịch sử commit cũ. Tài liệu lịch sử có thể chứa hướng đi đã được thay thế; không cộng hoặc trộn số liệu giữa các phiên bản.

## Bản đồ các giai đoạn

1. RLDD và GRU12/20: notebook `kaggle_01` đến `kaggle_05`, các module `training/*20.py`, `models/selected20`, `BAO_CAO_KHOA_MODEL_20261002.md`, và các báo cáo validation/test tương ứng.
2. Nhìn lệch và ưu tiên recall: `core/distraction_monitor.py`, `core/distraction_alerts.py`, `collect_distraction.py`, `DANH_GIA_VA_KE_HOACH_2_NGAY_20261003.md` và hướng dẫn thu dữ liệu.
3. State Farm và chuyển sang DMD: `kaggle_06_statefarm.ipynb`, `training/statefarm_train.py`, `NGHIEN_CUU_DMD_20261005.md`, `prepare_dmd.py` và `HUONG_DAN_TRAIN_DMD_123.md`.
4. DMD Gaze, Drowsiness, Distraction: các notebook `kaggle_dmd_*`, module train/test khóa checkpoint, bộ tạo notebook trong `tools/`, cấu hình/split/lock trong `exports/`.
5. Ghép các model và đánh giá video: `driver_system/`, notebook temporal final/video validation, công cụ quét policy và `reports/action_policy*`, `MODEL_CARD_DRIVER_SYSTEM_V3.md`, `BAO_CAO_KET_QUA_CUOI_20261008.md`.
6. Báo cáo: `report/BAO_CAO_KHUNG.md`, `BAO_CAO_TONG_KET_DAY_DU_DMS_20261008.md` và bản `.txt`. Tài liệu cộng tác: https://docs.google.com/document/d/1tW-ffErO15po9oFcCIh8oE8n61blfpx9Y3yu3EEIfos/edit?usp=sharing . Nội dung Google Docs không được xuất lại trong lần lưu trữ này.
7. Đóng gói demo công khai: repo `driver-monitoring-results` có README tiếng Anh, model release v1.0.0 và báo cáo. Các commit demo tiếp theo gồm `3c45fd3` (ngáp/âm thanh), `2a55507` (mất mặt/posture/âm thanh lặp) và `68b2b40` (trạng thái chốt và đặt lại posture).

## Checkpoint và khôi phục

Công cụ tải DMD tuần tự được lưu tại `tools/dmd_download/`; manifest URL có chữ ký được giữ riêng tại máy. `reports/recovery_history/` giữ các biên bản kiểm tra và metadata khôi phục RLDD ở thư mục phụ. Các file này là bằng chứng lịch sử, không phải lần chạy kiểm thử mới.

Checkpoint lớn và Face Landmarker được lưu trong Release private:
https://github.com/toafn11/driver-monitoring-system/releases/tag/research-archive-20261121

Gói `research-checkpoints-20261121.zip` lưu một bản cho mỗi SHA256. `reports/research_archive_20261121.json` liệt kê đường dẫn gốc, kích thước, checksum, tên member và checksum toàn gói. Sau khi tải, kiểm tra checksum rồi dùng `tools/restore_research_archive.py` để khôi phục. Công cụ không ghi đè file khác nội dung.

Gói model demo công khai vẫn ở https://github.com/toafn11/driver-monitoring-results/releases/tag/v1.0.0 .

## Phạm vi và kiểm chứng

Lưu mã nguồn, notebook, unit tests, hướng dẫn, báo cáo, metadata khóa model và các kết quả số đang có. Không đưa môi trường Python, dữ liệu huấn luyện gốc, video và contact sheet chứa ảnh người tham gia vào Git. Giữ các file đó nguyên tại máy. Không đưa credential hoặc script vận hành GitHub của máy vào repo.

Lần lưu trữ này kiểm tra notebook đọc được, mã Python biên dịch được, quét mẫu secret phổ biến, checksum archive và đồng bộ commit remote. Không chạy lại train/test nghiên cứu, không tạo số liệu độ chính xác mới. Những tính năng posture/mất mặt/ngáp bổ sung chỉ là quy tắc demo chưa validation, không thay đổi policy nghiên cứu đã khóa.

Bước tiếp theo: các thành viên clone repo demo để chạy; người viết báo cáo dùng repo private này để truy vết thí nghiệm và đọc đúng báo cáo của phiên bản cuối. Đánh giá webcam/video mới cần được ghi thành lần kiểm thử riêng.
