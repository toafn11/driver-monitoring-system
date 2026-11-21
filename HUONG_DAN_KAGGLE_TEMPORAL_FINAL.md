# Đánh giá cuối chính sách thời gian v3 trên DMD

## Đã khóa

Checkpoint giữ nguyên; cấu hình v3 từ reports/action_policy_v3_final/candidate_policy.json đã được khóa trước lần chạy này trong reports/temporal_final_lock.json và nhúng vào notebook. Người 7,23,36 đã có kết quả test phân loại ảnh; lần này là đánh giá bổ sung chính sách thời gian, không gọi là dữ liệu hoàn toàn chưa từng đánh giá.

Reference vẫn dùng điều kiện mắt nhắm 1.5 giây, gaze/hành vi 2 giây như validation. Chính sách dự đoán v3 dùng tham số khác theo cấu hình đã chọn. Không thay reference để làm đẹp điểm. Không chỉnh ngưỡng/seed/checkpoint theo kết quả cuối.

## Bước 1: đóng gói video tại laptop

PowerShell tại D:\hard\driver_monitoring:

```powershell
.\.venv-review\Scripts\python.exe -m tools.export_dmd_temporal_test --root "E:\dataset" --output "exports\dmd_temporal_test_v1.zip"
```

Chỉ lấy người 7,23,36 từ ba phần DMD đã giải nén; đúng camera mặt cho gaze/mắt-ngáp và thân cho hành vi. Không trích lại ảnh và không train. Cần đủ dung lượng cho bản ZIP video; script không ghi đè output đã có. Nếu thất bại giữa chừng, không upload bản thiếu temporal_test_manifest.json; sửa nguyên nhân rồi dùng tên output mới.

## Bước 2: Kaggle

1. Upload ZIP mới thành dataset **Private**, đợi xử lý xong.
2. Import `kaggle_dmd_temporal_final.ipynb` vào notebook mới.
3. Attach đúng hai Input: `dmd_temporal_test_v1` mới và `driver_system_v1` đã có. Không cần upload lại model hoặc dùng dataset validation cũ.
4. Bật GPU T4, Internet On để cài MediaPipe nếu thiếu.
5. Giữ `RUN_FINAL_EVALUATION=False`, chạy audit. Khi AUDIT PASSED, chuyển thành True rồi Save Version → Save & Run All. Giữ SAMPLE_FPS=10; đổi sẽ bị từ chối.
6. Tải `dmd_temporal_final_*.zip` trong Output và gửi lại.

## Báo cáo

report.json có chỉ số ảnh, coverage, sự kiện, đoạn âm, thời gian cảnh báo trên đoạn âm, số lần bắt đầu ở vùng chưa rõ nhãn; log từng frame nằm trong JSONL. COMPLETE.json chỉ xuất khi mọi video hoàn thành. Chính sách và checkpoint được lưu cùng báo cáo. Không có bước quét ngưỡng hoặc train.

Sự kiện tham chiếu suy ra từ annotation hành vi, không phải xác nhận buồn ngủ sinh lý/nguy hiểm ngoài thực tế. Delay tính sau thời điểm đủ thời lượng sự kiện tham chiếu; có chồng lấp là được tính bắt sự kiện. Camera được đánh giá theo nhánh riêng, chưa phải ba góc đồng bộ. Nhãn mắt chuyển tiếp không tính như mắt nhắm/mở rõ ràng. Unknown không được coi là âm hoặc an toàn.

## Đề xuất bước tiếp theo

Gửi ZIP kết quả cuối để đối chiếu bản khóa, tính lại số liệu và hoàn thiện bảng báo cáo. Nếu có điểm yếu, ghi rõ giới hạn; không dò lại ngưỡng trên bộ đánh giá này. Sau đó kiểm thử góc camera triển khai bằng video mới, webcam chưa bắt buộc.
