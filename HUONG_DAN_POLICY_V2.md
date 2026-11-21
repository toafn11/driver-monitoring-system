# Chính sách cửa sổ v2 — ứng viên validation

Đã quét 144 cấu hình mỗi nhánh (8 ngưỡng × 6 cửa sổ × 3 tỷ lệ); giữ nguyên checkpoint và reference_alerts từ results (9). Không chạy lại GPU, không xem/chỉnh trên test. Ở lượt trước đã quét phạm vi nhỏ hơn; lượt mở rộng là quá trình phát triển trên cùng validation, không phải xác nhận độc lập.

Điểm nhị phân dùng tổng xác suất nhóm: 1-P(open), 1-P(front), 1-P(safe_drive). Nó khác điểm cao nhất trong các lớp; ngưỡng 0.9 không so trực tiếp với ngưỡng max-class 0.7 cũ. Softmax chưa được hiệu chuẩn.

| Nhánh | Ngưỡng nhóm | Cửa sổ | Tỷ lệ dương tối thiểu |
|---|---:|---:|---:|
| Mắt nhắm | 0.40 | 0.8 giây | 60% |
| Nhìn ngoài front | 0.90 | 0.8 giây | 60% |
| Hành vi ngoài safe_drive | 0.90 | 1.2 giây | 100% |

Cửa sổ tính theo giây, không đếm số frame; chỉ ghi nhận thời gian dương giữa hai mẫu dương liền nhau. Mất dự đoán/không tìm được mặt => reset, không cộng bằng chứng. Khoảng mẫu >0.6 giây cũng reset. Điểm dưới ngưỡng là bằng chứng không đủ dương, không phải nhãn an toàn được xác nhận.

Tiêu chí tìm kiếm thử nghiệm đặt trước lượt quét: tối đa 1% thời gian cảnh báo trên đoạn âm có nhãn và tối đa 8 lần bắt đầu sai/giờ âm, rồi ưu tiên recall sự kiện. Đây là tiêu chí kỹ thuật do người triển khai đề xuất, chưa phải yêu cầu nghiệm thu đã được người dùng phê duyệt. Đoạn âm Gaze chỉ 31.5 giây nên ước lượng rất yếu.

## Kết quả trên toàn bộ validation dùng chọn cấu hình

- Mắt: 1/12 → 12/12; không bắt đầu sai trên khoảng 300.5 giây mắt mở có nhãn.
- Gaze: 4/10 → 8/10; không bắt đầu sai nhưng có 0.30 giây cảnh báo chồng lên đoạn âm.
- Hành vi: 39/83 → 67/83; 2 lần bắt đầu sai trên 928.5 giây âm; 2.08 giây cảnh báo chồng đoạn âm.
- Có 13 lần bắt đầu cảnh báo mắt và 17 lần Gaze trong vùng không có nhãn tham chiếu rõ; chưa xác định đúng/sai. Không bỏ qua hạn chế này khi báo cáo.

## Kiểm tra để riêng từng người

Mỗi lượt chọn cấu hình bằng hai người rồi đo người còn lại. Đây chỉ là kiểm tra chính sách; checkpoint gốc đã được chọn bằng validation cả ba người nên không phải đánh giá độc lập của toàn hệ thống.

- Mắt: tổng 12/12 sự kiện, 0 lần bắt đầu sai trên đoạn âm; 13 lần bắt đầu trong vùng không rõ nhãn.
- Gaze: 7/10; 0 lần bắt đầu sai nhưng cảnh báo chiếm 3.42% thời gian âm, vượt tiêu chí 1%.
- Hành vi: 70/83; 32 lần bắt đầu sai, chiếm 3.20% thời gian âm. Chưa đủ ổn định để chốt.

Không tuyên bố đạt 100% recall buồn ngủ hoặc không báo nhầm. Reference là sự kiện hành vi theo thời lượng; một cảnh báo chồng lên sự kiện được tính phát hiện. Delay tính từ lúc sự kiện đã đủ thời lượng tham chiếu, không phải lúc hành vi bắt đầu. Chính sách nhanh hơn có thể báo ở các lần nhắm ngắn, cần đánh giá/nhãn riêng trước dùng thực tế.

## Chạy ứng viên

Tại D:\hard\driver_monitoring:

```powershell
.\.venv-review\Scripts\python.exe -m driver_system.video --video "D:\video\tai_xe.mp4" --bundle "exports\driver_system_v1" --policy "reports\policy_validation_v2_extended\candidate_policy.json" --output "reports\candidate_run_01"
```

Chỉ thêm --body-visible khi video thấy thân trên/tay. Không truyền --policy thì vẫn dùng chính sách cũ. Khi dùng ZIP candidate, giải nén, mở terminal ở thư mục driver_system_candidate_v2 rồi chạy `python -m driver_system.video --bundle . --policy candidate_policy.json --video "VIDEO.mp4" --output run01`.

Bước tiếp theo: rà soát các cảnh báo trên vùng chưa có nhãn, bổ sung đoạn lái xe an toàn đủ dài và tiếp tục validation theo người. Không đổi checkpoint hoặc đánh giá lại test để chọn ngưỡng. Cấu hình mới giữ trạng thái ứng viên, không tự thay mặc định.
