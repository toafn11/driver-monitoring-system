# Thu dữ liệu và khóa ngưỡng module nhìn lệch

Đã có công cụ, chưa có dữ liệu thật đủ để kết luận chất lượng. Đây là hiệu chỉnh/đánh giá baseline dựa trên luật, không train một mạng mới. Chưa triển khai nhận diện dùng điện thoại trong bước này.

## 1 Chuẩn bị kịch bản và người tham gia
Thu trong lab hoặc cabin giả lập/xe đứng yên. Người quan sát khác bấm nhãn; người được ghi không nên tự bấm vì thao tác bàn phím làm thay đổi hướng đầu. Camera cố định, thấy mặt; đổi vị trí phải tạo phiên mới và calibration lại.
Pilot đề xuất12–20người, ít nhất2phiên/người với điều kiện sáng/kính khác nhau. Một người thử chỉ đủ kiểm tra công cụ, không đủ đánh giá khả năng khái quát. Chia nhóm người train/validation/test trước; mọi phiên của một người ở cùng split. Bộ ba người trong manifest.example chỉ minh họa cấu trúc.
Chuẩn bị trước nhãn hành vi theo kịch bản; không nhìn kết quả của thuật toán rồi quyết định nhãn:
- CALIBRATION: nhìn vị trí trước mặt đã quy định >=6giây, giữ đầu ổn định; không tính điểm.
- FORWARD: nhìn phía trước, các chuyển động nhỏ bình thường.
- GLANCE: liếc ngắn theo kịch bản <=0,7giây, sau đó nhìn trước. Đây là âm tính cho cảnh báo nhìn lệch kéo dài.
- AWAY: quay đầu/nhìn xuống có chủ đích >=3giây, nhiều mức độ quay; đây là sự kiện cần phát hiện. Với module head-pose hiện tại, cần ghi chú riêng các tình huống chỉ chuyển mắt mà không quay đầu.
- UNKNOWN: không xác định nhãn hành vi. Nếu người quan sát biết AWAY nhưng detector không thấy mặt, vẫn giữ AWAY để hệ thống bị tính bỏ sót; không đổi sang UNKNOWN để loại lỗi.
Mỗi phiên có các đoạn nhìn trước dài để đo báo sai/giờ, nhiều liếc ngắn và nhiều nhìn lệch dài trái/phải/lên/xuống. Trộn thứ tự, không cắt clip chỉ quanh ví dụ dễ. Ngưỡng3giây ở kịch bản là định nghĩa thí nghiệm có chủ đích, không được trình bày thành chuẩn an toàn và không đổi sau khi xem test.

## 2 Thu phiên
```powershell
cd D:\hard\driver_monitoring
.\.venv-review\Scripts\python.exe collect_distraction.py --subject s01 --session s01_a --record-video
```
--record-video chủ động lưu video để người gán nhãn xem lại; bỏ cờ này chỉ lưu pose/nhãn sơ bộ. Không tự upload. Video có người nên giữ riêng. Dữ liệu trong data/distraction đã được gitignore.
Phím1=FORWARD,2=GLANCE,3=AWAY,0=UNKNOWN,Q=kết thúc. Sáu giây đầu không chuyển khỏi CALIBRATION. Nhãn chuyển ở mẫu tiếp theo sau phím; phím bấm chỉ là nhãn sơ bộ, có độ trễ người quan sát.
File: poses.csv, annotations.csv, session.json và review.avi nếu bật ghi. Mỗi frame video tương ứng một dòng poses.csv; dùng timestamp_s để gán thời gian, không lấy frame/10 khi có lag.

## 3 Rà nhãn và chia tập
Xem lại video, sửa start_s/end_s trong annotations.csv cho đúng hành vi thực. Kiểm tra chéo một phần bởi người thứ hai. Đoạn mơ hồ ghi UNKNOWN. Annotation phải liên tục, không chồng lấn, phủ từ timestamp đầu đến timestamp cuối; chỉ calibration ở đầu. Đừng thay timestamp của poses.csv.
Chỉ sau rà soát mới đặt reviewed=true trong session.json. Phiên bị ngắt bất thường có completed=false bị chặn; quay lại phiên mới hoặc sửa/kiểm tra dữ liệu trước khi xác nhận completed=true.
Sao chép distraction_manifest.example.json thành distraction_manifest.json, điền TẤT CẢ người/phiên đã phân nhóm (train/val/test). ID phiên duy nhất. Không chia ngẫu nhiên frame. Tập train dùng phát triển; bộ quét hiện chỉ dùng validation. Hoàn tất cả manifest trước khóa, không đổi sau đó.

## 4 Quét validation
```powershell
.\.venv-review\Scripts\python.exe -m training.distraction_eval --manifest distraction_manifest.json --output reports/distraction_select_v1 --mode select
```
27 cấu hình: yaw25/30/35độ, pitch15/20/25độ, thời gian1/1,5/2giây. Mỗi phiên hiệu chỉnh ban đầu độc lập; không dùng nhãn AWAY để hiệu chỉnh. Chọn eventF1 tổng cao nhất; hòa ưu tiên ít báo sai/giờ rồi recall. Test không được đọc trong bước này. Đây là tiêu chí nghiên cứu hiện tại, không phải chứng nhận an toàn. Kèm báo cáo theo người để tránh che điểm yếu của từng người.
Đầu ra: sweep.json,report.json,distraction_lock.json. Lock ghi cấu hình/hash mã/hash manifest/hash dữ liệu validation. Không dùng chỉ số giả lập trong unittest để tuyên bố hiệu quả thật.

## 5 Đánh giá test một lần sau khóa
```powershell
.\.venv-review\Scripts\python.exe -m training.distraction_eval --manifest distraction_manifest.json --output reports/distraction_test_v1 --mode test --lock reports/distraction_select_v1/distraction_lock.json
```
Chỉ chấp nhận code/manifest/validation còn đúng fingerprint. Không chỉnh cấu hình sau test. Muốn nghiên cứu tiếp phải báo cáo rõ test đã mở, dùng giao thức đánh giá mới. Mỗi sự kiện AWAY chỉ được ghép một yêu cầu cảnh báo; các yêu cầu thêm trong cùng sự kiện tính FP và duplicate. Cảnh báo trên UNKNOWN báo riêng, không biến thành TP. Phiên không đủ calibration bị chặn, không âm thầm bỏ qua.
Chỉ số: eventPrecision/Recall/F1, báo sai trên đoạn âm tính mỗi giờ, p50/p95 độ trễ từ onset nhãn đến yêu cầu cảnh báo, tỷ lệ UNKNOWN và theo người. Độ trễ này là replay logic, chưa bao gồm camera/âm thanh thực; false-alarm theo cửa sổ không phải false-alarm/giờ.

## 6 Dùng cấu hình đã khóa trên webcam
```powershell
.\.venv-review\Scripts\python.exe -m demo.live_locked20 --distraction-only --distraction-lock reports/distraction_select_v1/distraction_lock.json
```
Cấu hình trong lock ưu tiên hơn --yaw-deg/--pitch-deg/--away-seconds, đồng thời kiểm tra hash module. Lock hiện chứa đường dẫn tuyệt đối để xác minh dữ liệu: chạy selection/test trên cùng workspace; chưa phải gói portable cho Kaggle. Giữ các artifact model buồn ngủ riêng, không dùng lock nhìn lệch thay threshold_lock.json của GRU.
