# Bản ứng viên cảnh báo v3 — 07/10/2026

## Kết quả và quyết định

Giữ nguyên ba checkpoint; thay thử nghiệm bộ lọc hành vi bằng ba nhóm: điện thoại, nói chuyện với hành khách, và hành vi khác. Nhánh mắt/Gaze giữ cấu hình ứng viên v2; hạn chế Gaze chưa được giải quyết trong lượt này. Không tự thay mặc định và không tuyên bố hoàn tất kiểm chứng thực tế.

Đã rà soát 32 lần bắt đầu cảnh báo sai của cách chọn cấu hình v2 khi để riêng từng người: tất cả thuộc người 13; 23 lần nhãn dự đoán cao nhất là talking_to_passenger, 2 texting_left, 2 radio, 2 reach_side, 3 safe_drive. Các trường hợp safe_drive vẫn cảnh báo vì tổng xác suất các lớp ngoài safe lớn hơn ngưỡng nhóm; không phải nhãn sai được xác nhận chỉ từ argmax.

Đã thử bật/tắt riêng và nhóm hành vi; các lượt đầu không cải thiện, được giữ trong reports/action_policy_v3 và action_policy_v3_groups để truy vết. Lượt mở rộng chọn cấu hình sau:

- Điện thoại: tổng xác suất >=0.6.
- Hành vi khác (không gồm nói chuyện): tổng xác suất >=0.5.
- Nói chuyện: xác suất >=0.9 và 3 giây bằng chứng.
- Điện thoại/hành vi khác: 1.2 giây bằng chứng; cho phép gián đoạn điểm số dưới 0.2 giây nhưng không cộng thời gian âm; mất quan sát reset ngay.
- Ngưỡng tắt thấp hơn ngưỡng bật 0.1; tắt ngay khi tất cả nhóm dưới ngưỡng tắt. Chờ 1 giây trước khi kích hoạt lại. Khoảng cách mẫu >0.6 giây reset.

| Đánh giá hành vi | V1 cố định | V2 chọn theo từng fold | V3 chọn theo từng fold |
|---|---:|---:|---:|
| Sự kiện phát hiện | 39/83 | 70/83 | 72/83 |
| Bắt đầu cảnh báo trên đoạn âm | 2 | 32 | 3 |
| Thời gian cảnh báo chồng đoạn âm | 1.61 giây | 29.70 giây | 3.09 giây |

V3 fit trên cả ba người: 72/83, 0 lần bắt đầu sai trên 928.5 giây âm, 1.71 giây chồng đoạn âm; 1 lần bắt đầu ở vùng chưa có nhãn rõ. Không dùng số 0 này thay kết quả để riêng từng người.

Khi chọn bằng hai người rồi đo người còn lại: người 5 đạt 25/28 và 3 lần bắt đầu sai; người 13 đạt 23/25 và 0; người 29 đạt 24/30 và 0. Tổng còn 11 sự kiện bỏ sót. Có 3 lần bắt đầu trong vùng không có nhãn rõ, chưa phân loại đúng/sai.

Các sự kiện tham chiếu giữ nguyên từ results (9); metric là có chồng lấp với sự kiện hành vi, không phải độ chính xác cảnh báo nguy hiểm ngoài thực tế. Delay đo từ lúc sự kiện đủ thời lượng tham chiếu. Dữ liệu ba người được dùng lặp lại để phát triển; phép để riêng người chỉ kiểm tra cách chọn chính sách, vì checkpoint đã được chọn bằng validation và thiết kế nhóm cũng dựa trên quan sát các lỗi validation. Không gọi đây là test độc lập. Chưa xem video gốc để xác nhận ngữ cảnh; chẩn đoán dựa trên log và annotation.

## Chạy thử tại dự án

```powershell
.\.venv-review\Scripts\python.exe -m driver_system.video --video "D:\video\tai_xe.mp4" --bundle "exports\driver_system_v1" --policy "reports\action_policy_v3_final\candidate_policy.json" --output "reports\candidate_v3_run01" --body-visible
```

Chỉ thêm --body-visible khi video thấy rõ thân trên/tay. Không truyền --policy thì dùng V1 như cũ. Không cần webcam hoặc train lại Kaggle cho lượt phân tích đã thực hiện.

Gói portable: giải nén driver_system_candidate_v3.zip, vào thư mục driver_system_candidate_v3 rồi dùng `python -m driver_system.video --bundle . --policy candidate_policy.json --video "VIDEO.mp4" --output run01 --body-visible`.

## Chưa chốt cuối

Cấu hình này là ứng viên để thử trên video tiếp theo. Cần kiểm tra các đoạn chưa rõ nhãn và đoạn an toàn đủ dài từ người/góc quay khác, chốt trước định nghĩa sự kiện cần cảnh báo. Không dùng lại test để dò ngưỡng. Nếu không có dữ liệu độc lập thì báo cáo phải giữ giới hạn này.
