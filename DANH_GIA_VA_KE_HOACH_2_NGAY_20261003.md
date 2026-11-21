# Đánh giá dự án và kế hoạch 03–04 tháng 10 năm 2026

## Quyết định
Ưu tiên hoàn thiện và kiểm chứng nhìn lệch kéo dài cùng cảnh báo. Giữ nguyên GRU12 FP32 seed43 và ngưỡng0,45 làm baseline buồn ngủ; không mở thêm vòng tối ưu dựa trên test RLDD. Mục tiêu hai ngày là một demo có thể tái lập cùng bảng kết quả trung thực, không phải tuyên bố hệ thống an toàn sẵn sàng triển khai trên xe.

## Đánh giá toàn bộ theo bằng chứng
| Hạng mục | Bằng chứng | Đánh giá |
|---|---|---|
|Đúng mục tiêu thuyết minh|Mục12–16 yêu cầu buồn ngủ, hướng nhìn, dùng điện thoại, âm thanh, hiệu năng, dữ liệu Việt Nam|Mới hoàn thành một phần; chưa đủ nghiệm thu toàn bộ phạm vi|
|Pipeline dữ liệu RLDD|122video,60người; timestamp thật, cache provenance, split theo người; train43374/val15005/test15226 window|Phần có cơ sở kỹ thuật tốt nhất; nhiều cachefix có regression tests|
|Model buồn ngủ|12 thí nghiệm; regularized12 đạt meanvalF1 .75081, chọn seed43; threshold validation0,45|Có baseline tái lập và so sánh ablation, chưa chứng minh tổng quát tốt|
|Test buồn ngủ|F1 .61956, recall .70995, báo nhầm trên cửa sổ tỉnh .46737|Chưa đủ tốt cho cảnh báo thực tế; không giấu chênh lệch với validation|
|Nhìn lệch|Calibration, persistence, hysteresis, UNKNOWN, cooldown, event log, sweep/test-lock|Có chức năng và tests, chưa có dữ liệu người thật để công bố accuracy|
|Dữ liệu nhìn lệch|Audit03/10:0phiên,0người validation,0event|Điểm chặn ưu tiên cao nhất; thiếu dữ liệu không thể giải quyết chỉ bằng viết code|
|Điện thoại|Chưa có module use/no-use được tích hợp và kiểm chứng|Thiếu mục13/15; không gọi cúi đầu là dùng điện thoại|
|Webcam|Đã mở camera ngoài sandbox; smoke30giây9,82FPS nhưng0face/0prediction|Chứng minh đọc camera, không chứng minh nhận diện thực tế|
|Âm thanh|Worker không chặn; nay có log API start/completed/error/queue delay|Đã có mã và mock tests; cần người thật nghe xác nhận, API start không phải onset vật lý|
|Tối ưu hóa|Benchmark validation FP32/INT8 mới trên cùng checkpoint|Có kết quả thực nghiệm; INT8 nhỏ hơn nhưng chậm hơn nên không triển khai|
|Tài liệu|README legacy trộn MediaPipe/GRU mới và BiLSTM cũ|Đã tách hướng dẫn hiện hành và giữ README legacy làm tham khảo|
|Git/cloud|Mã mới và nhiều artifact còn local; upload model/report từng bị chặn|Chưa đồng bộ hoàn toàn; không mô tả như đã chuyển cả chat lên cloud|

Không chấm một phần trăm hoàn thành chung: số lượng file hoặc số unit test không đo khả năng nhận diện.

## Rủi ro nghiên cứu cần xử lý
1. Test đã được xem. Không chọn lại threshold/model dựa trên nhóm49–60. Nghiên cứu tiếp phải dùng train/validation hoặc giao thức test mới, và công bố việc test cũ đã mở.
2. Cửa sổ4giây stride1giây chồng lặp. 73.605window không phải73.605quan sát độc lập. Không chia ngẫu nhiên frame/window giữa các tập, không tính độ tin cậy như mẫu độc lập.
3. Cấu hình giảm overfit đổi đồng thời hidden/dropout/lr/weight decay. Kết luận được là cấu hình kết hợp tốt hơn trên validation, không tách được đóng góp từng tham số.
4. Seed43 được chọn bằng validation; không báo số tốt nhất như trung bình ba seed. Threshold0,45 cũng đã tối ưu validation.
5. Metadata/camera-domain khác người: subject47 khó không có nghĩa lỗi mất mặt. Chưa kiểm tra trực quan video, không kết luận nhân quả về biểu hiện sinh lý.
6. Nhìn lệch là head-pose proxy; không đo toàn bộ attention nhận thức. NORMAL không có nghĩa chắc chắn tập trung. Camera chỉ thấy mặt không đủ cho phone-use.
7. Legacy training có đường sinh dữ liệu giả và split ngẫu nhiên theo mẫu, đồng thời sampler+weightedloss. Các ảnh biểu đồ legacy chưa có provenance phải để phụ lục, không trộn với kết quả RLDD hiện tại.
8. Dataset thuyết minh NTHU và 68landmarks/CNN-LSTM khác hiện thực RLDD/478landmarks/GRU. Cần bảng thay đổi và giải trình GVHD; không tự sửa hồ sơ đã duyệt.

## Việc đã triển khai ngay ngày 03/10
- training/distraction_readiness.py: kiểm tra phiên, nhãn rà soát, manifest chia theo người, thống kê sự kiện/âm tính; không đọc annotation test khi có manifest xác định test. Chạy audit xác nhận chưa có dữ liệu.
- training/benchmark_quant20.py: thử dynamicINT8 GRU+Linear trên validation, giữ threshold 0,45; không đọc test, không thay checkpoint.
- core/distraction_alerts.py: log loại sự kiện sound_api_start/completed/error, queue_delay, canceled/full; tests dùng beep giả, không tự phát tiếng.
- Tách hướng dẫn README; viết khung báo cáo với số liệu đã có và đánh dấu thiếu bằng chứng.

## Benchmark tối ưu hóa
Windows11, PyTorch2.14.0+cpu,1thread,batch1;20warmup,200lần đo trên mẫu validation. Đánh giá F1 trên toàn bộ validation cũng batch1. Chỉ thời gian model, không có camera/MediaPipe/âm thanh.
| Phiên bản | ValidationF1 | Serialized state_dict | median | p95 |
|---|---:|---:|---:|---:|
|FP32|77,4865%|26.559bytes|0,8805ms|0,9992ms|
|DynamicINT8|77,4465%|12.973bytes|1,6742ms|1,8291ms|
State_dict không phải kích thước cả gói triển khai/checkpoint. Giảm khoảng51,2% bytes nhưng chậm hơn; giữ FP32. Một lần benchmark trên máy này, không suy rộng sang mọi CPU. API quantization phát deprecation warning ở runtime hiện tại: script là thí nghiệm tái lập bằng phiên bản đã ghi, chưa đóng gói deployment INT8.
Nguồn phương pháp: https://pytorch.org/blog/quantization-in-practice/ . Nén có overhead runtime, không mặc định nhanh hơn.

## Kế hoạch hai ngày
### Ngày 03/10 — Khóa phạm vi và thu bằng chứng
- Đầu buổi (agent, đã làm): audit, baseline bất biến, benchmark tối ưu, sửa log âm thanh, khung báo cáo.
- 60–90phút kế tiếp (nhóm): setup camera nhìn đủ mặt, kiểm tra pose khi quay trái/phải/cúi/ngẩng, kiểm tra calibration; đo đúng 10FPS và nghe tiếng. Đạt khi có ít nhất1phiên đủ face-valid và cảnh báo xảy ra/khôi phục đúng kịch bản. Nếu không đạt, chỉ sửa capture/calibration trước khi mở rộng.
- 2–4giờ (nhóm): thu pilot với người quan sát gán nhãn. Mục tiêu thực dụng6–10người trong hai ngày nếu có thể huy động;2phiên/người, tối thiểu5phút/phiên, xen đoạn âm tính dài và10–15sự kiện đa dạng. Chốt người cho train/val/test trước khi thu (ví dụ6người:2/2/2;10người:4/3/3). Đây là pilot nhỏ, không đủ đại diện quần thể; ưu tiên đủ người hơn nhiều clip một người.
- Cuối buổi (nhóm+agent): rà nhãn video, kiểm tra chéo khoảng20%phiên; không nhấn reviewed=true hàng loạt. Có manifest cố định, dùng readiness audit; kiểm tra calibration trước selection. Nếu chỉ có1–2người, ghi rõ smoke test và không công bố độ chính xác tổng quát.
- Điện thoại: chỉ khảo sát framing và dữ liệu/giấy phép nếu còn thời gian. Không đặt train phone-use thành đường găng48giờ khi dữ liệu nhìn lệch chưa có.

### Ngày 04/10 — Validation, khóa và báo cáo
- Buổi đầu (agent sau khi nhận dữ liệu): quét27cấu hình, so sánh default và selected trên cùng validation; báo theo người, recall, FP/giờ, latency. Chọn theo protocol đã ghi trước; không thay mục tiêu sau khi nhìn test.
- Sau chốt (agent): khóa config/hash/mã, chạy test nhìn lệch một lần trên người giữ riêng; tạo bảng sự kiện, coverageUNKNOWN và âm tính đã quan sát bao nhiêu phút. Không chấp nhận claim0báo sai/giờ từ vài phút âm tính như độ tin cậy cao.
- Buổi sau (nhóm): chạy demo thống nhất drowsy + head-away, quay clip≤2phút theo thuyết minh; đo end-to-end/âm thanh bằng quan sát độc lập, không suy FPS từ inferenceGRU. Không ghi cảnh lái xe thật mất tập trung.
- Cuối ngày (agent+nhóm): hoàn thiện báo cáo, ảnhsơ đồ, bảng ablation, nhược điểm, hướngphone-use; đóng gói code/config/checkpoint đã chọn và hướng dẫn. Chưa có quyền upload artifact thì giữ local.

## Cổng quyết định khi thiếu thời gian
- Không có dữ liệu thật đã rà nhãn: bàn giao demo + tests, ghi chưa đánh giá nhìn lệch; không điền số giả.
- Nhìn lệch báo nhầm cao: ghi baseline chưa đạt, giữ nguyên test và liệt kê lỗi; không âm thầm chỉnh ngưỡng test.
- Phone-use chưa xong: báo mục tiêu chưa hoàn thành/giới hạn, trao đổi GVHD về phạm vi, không gán phone từ pitch.
- Không đủ thời giantrain: không tăngepoch/model lớn. Đầu tư vào framing, calibration, nhãn và chất lượng sự kiện trước.

## Cấu trúc thư mục báo cáo đề xuất
report/00_de_cuong.md;01_gioi_thieu.md;02_co_so_va_lien_quan.md;03_du_lieu_va_phuong_phap.md;04_thiet_ke_he_thong.md;05_thuc_nghiem.md;06_ket_luan.md;figures/;tables/;appendices/.
Bản khung tổng nằm ở report/BAO_CAO_KHUNG.md. Mỗi bảng phải trỏ tới JSON/CSV nguồn, checkpoint/hash và split. Chưa xuất DOCX/PDF vì còn thiếu số liệu pilot; có thể dựng Word sau khi chốt dữ liệu, không thay bản thuyết minh.
