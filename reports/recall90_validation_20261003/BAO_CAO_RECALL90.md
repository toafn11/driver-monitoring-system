# Phân tích mục tiêu recall 90% trên validation

Ngày 03/10/2026. Giữ nguyên GRU12 regularized seed43. Đây là phân tích bổ sung sau khi test cũ đã được báo cáo; chỉ đọc validation, không chạy lại test và không thay checkpoint/ngưỡng đã khóa.

## Kết quả

| Ngưỡng | Recall buồn ngủ | Precision buồn ngủ | Báo nhầm trên cửa sổ tỉnh | Macro-F1 |
|---|---:|---:|---:|---:|
| 0.500000000 | 75.98% | 77.66% | 22.60% | 76.68% |
| 0.450000000 | 81.93% | 75.86% | 26.96% | 77.49% |
| 0.357742906 | 90.01% | 70.12% | 39.66% | 74.77% |

Chọn ngưỡng lớn nhất đạt đủ số mẫu dương được phát hiện để recall tổng ≥90%, dùng phép so sánh P(DROWSY) >= threshold và xử lý đồng hạng. Đây là điểm có FPR thấp nhất trong các ngưỡng đạt mục tiêu trên validation cố định. JSON giữ đủ độ chính xác; không nhập ngưỡng làm tròn0,36 nếu muốn tái lập số liệu.

## Khác biệt giữa từng người

| Người validation | Recall buồn ngủ tại ngưỡng thử nghiệm |
|---|---:|
| rldd:37 | 73.00% |
| rldd:38 | 89.65% |
| rldd:39 | 90.70% |
| rldd:40 | 85.62% |
| rldd:41 | 98.73% |
| rldd:42 | 96.75% |
| rldd:43 | 86.07% |
| rldd:44 | 91.71% |
| rldd:45 | 100.00% |
| rldd:46 | 98.84% |
| rldd:47 | 65.95% |
| rldd:48 | 99.84% |

## Ràng buộc báo nhầm

| Giới hạn FPR | Recall validation cao nhất thỏa giới hạn | Đạt90%? |
|---|---:|---|
| 10% | 55.10% | Không |
| 20% | 70.98% | Không |
| 30% | 84.37% | Không |
| 40% | 90.21% | Có |

## Kết luận và cách sử dụng

- Recall tổng90,01% đạt trên tập validation đã dùng chọn ngưỡng; không chứng minh đạt90% trên test/người mới hoặc trên mọi người.
- Giảm ngưỡng giúp giảm bỏ sót nhưng tăng báo nhầm; không cải thiện khả năng phân biệt của model. Chưa nên thay cấu hình cảnh báo mặc định.
- Giữ models/selected20/threshold_lock.json ở0,45. candidate_threshold.json là phương án thí nghiệm riêng, không phải kết quả test mới.
- Chưa được quy tỷ lệ FPR theo cửa sổ thành số cảnh báo mỗi giờ; cửa sổ chồng lặp. Làm smoothing/persistence sẽ thay đổi recall/độ trễ, phải đánh giá bằng sự kiện và dữ liệu riêng.
- Muốn chốt phương án90% cần quy định thêm mức báo nhầm chấp nhận được, thu dữ liệu độc lập và đánh giá cấu hình đóng băng. Không chỉnh tiếp theo test RLDD đã mở.
- Đây là nhánh buồn ngủ. Mục tiêu recall sự kiện nhìn lệch vẫn cần pilot có nhãn riêng.

## Tái lập

```powershell
.\.venv-review\Scripts\python.exe -m training.recall_target20 --data D:\hard\driver_monitoring_recovery\locked_data --output reports/recall90_validation_new --target 0.90
```

File analysis.json chứa fingerprint và bảng từng người; operating_curve.csv chứa tất cả ngưỡng phân biệt; candidate_threshold.json lưu ngưỡng thử nghiệm. Bốn unit tests đã qua: chọn ngưỡng lớn nhất, đồng hạng, đối chiếu đường cong và đầu vào không hợp lệ.
