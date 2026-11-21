# Định hướng phát hiện mất tập trung theo thuyết minh

Ngày rà soát 02/10/2026. Nguồn chính: D:/hard/ThuyetMinhDeTai_fin.docx; đối chiếu mã nguồn hiện tại. Đây là đề xuất triển khai, không sửa bản thuyết minh đã duyệt.

## Kết luận
Đưa trọng tâm trở lại hệ thống giám sát tài xế: phát hiện nhìn lệch đường kéo dài và dùng điện thoại, cảnh báo theo thời gian, đồng thời giữ buồn ngủ là một nhánh độc lập. Không coi kết quả RLDD là kết quả nhận diện mọi dạng mất tập trung. Không gọi score thủ công là phần trăm mức tập trung được đo/hiệu chuẩn.

## Đối chiếu thuyết minh
| Mục | Yêu cầu | Hiện trạng | Việc cần làm |
|---|---|---|---|
|12|Dữ liệu tỉnh/buồn ngủ/mất tập trung; hướng nhìn; so sánh accuracy/latency/FPS|RLDD mới có ALERT/DROWSY, GRU12/20|Bổ sung dữ liệu gaze/hành vi và đánh giá end-to-end|
|13.1,13.2|Hướng đầu và dùng điện thoại|Có head pose, gaze proxy; chưa có nhánh điện thoại đã kiểm chứng|Tách nhánh visual distraction và phone-use|
|13.2|Lab/cabin giả lập, RGB ban ngày/đèn; không tích hợp phần cứng nhúng|Webcam laptop phù hợp; chưa có benchmark cabin địa phương|Thu kịch bản trong môi trường mô phỏng, không cần mua phần cứng nhúng lúc này|
|14.2|68 landmarks, CNN/LSTM, NTHU-DDD test|MediaPipe478 điểm, GRU, RLDD|Giải thích thay đổi phương pháp/dataset với GVHD; không trình bày như đã thực hiện đúng nguyên văn|
|15.1|Phân loại dùng điện thoại/không dùng; dữ liệu Việt Nam; kính/ánh sáng/góc đầu|Chưa đủ bằng chứng|Tạo nhãn và thử nghiệm theo người, phiên, điều kiện|
|15.2|Cảnh báo âm thanh, đo độ trễ, video demo|Demo cũ âm thanh TODO; demo mới chỉ nhánh buồn ngủ|State machine thời gian, âm thanh không chặn inference, ghi log sự kiện|
|12.4,16|Nén model, so sánh hiệu năng, mã nguồn/model/báo cáo/video ≤2 phút|Có ablation GRU, chưa chứng minh quantization/pruning|Benchmark bản float/quantized khi pipeline chức năng ổn; pruning chỉ khi có lợi đo được|

Dừng tối ưu buồn ngủ trong sprint kế tiếp là hợp lý, nhưng chỉ gọi là baseline đã đánh giá: test F1 61,96%, recall70,99%, false-positive46,74% theo cửa sổ. Chưa đạt chất lượng cảnh báo thực tế.

## Phát hiện cụ thể trong mã nguồn
- core/attention_scorer.py gộp mắt30%, PERCLOS25%, gaze25%, miệng10%, chuyển động đầu10%. Tín hiệu mắt/miệng tốt có thể che mất hành vi nhìn ra ngoài.
- Đã tái lập với FaceFeatures(ear_avg=.32,mar=.3,yaw=50,pitch=0,perclos=0,gaze_zone='FAR_RIGHT'), lặp30 lần: trả80.0, FOCUSED. Đây là kiểm thử logic giả lập, không phải kết quả video thật.
- demo/live_demo.py chỉ gọi _trigger_alert khi DANGER/DROWSY; không cảnh báo trực tiếp DISTRACTED. Âm thanh là TODO.
- core/face_analyzer.py phân vùng hiện dựa chủ yếu vào góc đầu tuyệt đối; tên LEFT_MIRROR/RIGHT_MIRROR không chứng minh thật sự đang nhìn gương. Iris trong khung mắt là proxy, chưa là gaze được hiệu chuẩn theo cabin.
- demo/live_locked20.py chỉ dùng classifier ALERT/DROWSY, không có phone detector. Cache raw9 không chứa ảnh bàn tay/điện thoại; không thể train nhánh điện thoại chỉ từ cache này.

## Thiết kế đề xuất
Dùng một nguồn frame có timestamp, sau đó chạy các nhánh độc lập:
1. Chất lượng: mặt có quan sát được không, pose có hợp lệ không, camera có gián đoạn không.
2. Buồn ngủ: giữ GRU12/threshold0.45 để tái lập kết quả, chưa đổi bằng test.
3. Nhìn lệch đường: yaw/pitch tương đối sau calibration, hỗ trợ gaze nếu kiểm chứng được, đo thời lượng bằng monotonic time.
4. Dùng điện thoại: detector nhẹ trên ảnh vùng tài xế, rồi xác nhận quan hệ phone-hand/phone-ear và persistence. Có điện thoại trong cabin hoặc trên giá đỡ chưa đồng nghĩa sử dụng.
5. Bộ quản lý sự kiện: tổng hợp cờ độc lập, không lấy trung bình để tín hiệu an toàn che tín hiệu nguy cơ. Drowsy, looking-away và phone-use có thể đồng thời xuất hiện.

Trong thiếu bối cảnh đường/xe, chỉ kết luận quan sát được nhìn lệch hoặc hành vi phụ. Không khẳng định phát hiện mọi mất tập trung nhận thức (ví dụ mắt nhìn thẳng nhưng suy nghĩ việc khác). Không tự gọi nhìn xuống là dùng điện thoại. Mất mặt là UNKNOWN/giảm khả năng quan sát; không ép thành tỉnh táo hoặc buồn ngủ. Quay đầu mạnh có thể làm mất mặt nên báo cáo cả tỷ lệ không quan sát được trên sự kiện thật.

## Thứ tự triển khai
### P0 Nhìn lệch kéo dài và cảnh báo
Tạo core/distraction_monitor.py và core/alert_manager.py riêng. Calibration nhìn trước5–10giây khi đứng yên; dùng trung vị pose, kiểm tra độ ổn định, cho phép hiệu chỉnh lại khi đổi vị trí camera. Không dùng nhãn test để calibration.
Dùng trạng thái NORMAL → PENDING → WARNING → RECOVERY, cộng UNKNOWN cho chất lượng. Đo bằng giây, không bằng số frame. Áp dụng hysteresis khi trở lại, cooldown âm thanh và giữ log start/end/reason. Không gộp khoảng mất quan sát dài thành thời gian liên tục đã xác nhận nhìn lệch. Một lần nhìn gương ngắn có thể chưa cảnh báo; nhìn bên kéo dài vẫn cần xét nguy cơ, không miễn trừ vô hạn vì tên zone là MIRROR.
Ngưỡng góc và thời gian là tham số cần chọn bằng validation mới. Có thể bắt đầu sweep duration1/1.5/2giây, yaw25/30/35độ tương đối; đây chỉ là ứng viên thí nghiệm, không phải chuẩn an toàn đã xác nhận. Pitch phải kiểm tra dấu bằng động tác ngẩng/cúi thật, camera mirror chỉ áp dụng cho hiển thị.
Nhánh nhìn lệch hoạt động trên frame hiện tại; không chờ buffer4giây của GRU. Âm thanh chạy bất đồng bộ, UI ghi lý do và thời gian kéo dài. Test synthetic: nhìn bên ngắn/dài, jitter, mất mặt, lag camera, recovery, cooldown.

### P1 Điện thoại và dữ liệu phù hợp
Chốt góc camera nhìn cả mặt và vùng tay/ngực. Prototype detector pretrained để kiểm tra khả năng quan sát, sau đó fine-tune và đánh giá đúng nhãn hành vi. So sánh baseline detector+persistence với lightweight image classifier nếu dữ liệu nhãn cho phép; không tự đặt YOLO và classifier vào cùng bảng accuracy khi khác tác vụ/nhãn.
Mục tiêu nhãn đầu tiên: PHONE_TO_EAR, PHONE_INTERACTION, PHONE_PRESENT_NOT_USED, NO_PHONE_USE, UNKNOWN. Tách annotation object box khỏi action start/end. Không suy ra use chỉ từ phone box. Không khẳng định ánh sáng/kính/khoảng cách đã được giải quyết nhờ geometric features.
Ưu tiên khảo sát SynDD2 vì video có nhãn bắt đầu/kết thúc hành vi và vùng nhìn, bối cảnh xe đứng yên phù hợp mô phỏng. Bài báo2022 mô tả ba camera, điều kiện có/không mũ/kính. Chưa xác minh tải được dữ liệu hoặc quyền tái phân phối; kiểm tra license và manifest trước khi download/train.
DMD của Vicomtech là phương án đối chiếu có annotation distraction/fatigue/gaze. Trang chủ bị timeout khi rà soát nhưng repo chính thức truy cập được. Không nhầm với Warwick-JLR cũng tên DMD. DMD công bố ban đầu2020, Drive&Act2019 nên cần giải trình nếu sử dụng trong khi thuyết minh giới hạn dataset5năm gần đây. Không đổi năm xuất bản thành năm tải.
Không thay nhãn ALERT của RLDD thành FOCUSED: nhãn đó chỉ mô tả trạng thái buồn ngủ, không chứng minh luôn nhìn đường.

### P2 Kiểm thử người Việt và hoàn thiện báo cáo
Pilot đề xuất12–20 người trong lab/cabin giả lập; đây là số lượng thực dụng để bắt đầu, không bảo đảm đủ đại diện. Mỗi người2phiên, điều kiện sáng/kính đa dạng nếu khả thi. Gán mã người, phiên, vị trí camera; chia train/val/test theo người trước khi tách clip. Mọi view đồng bộ và clip liền kề của một người nằm cùng split.
Kịch bản: nhìn trước; liếc gương ngắn; nhìn bên lâu; nhìn xuống không điện thoại; điện thoại trên giá không dùng; dùng điện thoại ở tai/tay; tay lên mặt không điện thoại; mất mặt/che camera. Tạo tập âm tính dài để đo báo nhầm; không cố tình gây buồn ngủ hay mất tập trung khi lái xe thật.
CSV sự kiện: subject_id,session_id,video_path,start_s,end_s,event_type,visibility,camera_id,split. Ground truth do người gán độc lập với model. Kiểm tra chéo một phần và xử lý bất đồng annotation. Đặt trước quy tắc onset/offset, vùng mơ hồ và ghép alert với event; mỗi event chỉ tính một TP, alert lặp tính riêng.
Chỉ số chính: event precision/recall/F1 theo loại; số cảnh báo sai/giờ trên đoạn âm tính; độ trễ onset thật→âm thanh đầu tiên p50/p95; tỷ lệ UNKNOWN; số lần cảnh báo lặp/sự kiện. Phân biệt thời gian xác nhận persistence với latency xử lý. Báo cáo thêm frame-F1, FPS lấy mẫu, median/p95 inference và end-to-end trên đúng máy thử nghiệm. Không biến false-positive theo cửa sổ thành cảnh báo/giờ.
Chọn cấu hình/ngưỡng trên validation, khóa trước test riêng cho nhánh mất tập trung. RLDD test đã mở chỉ dùng báo cáo nhánh buồn ngủ, không phải test chung mới. Không có ngưỡng nghiệm thu số cụ thể trong mục16 thuyết minh; cần thống nhất mục tiêu đo được với GVHD, không tự tuyên bố đạt.

## Điều chỉnh diễn giải khoa học
Thuyết minh dùng từ multi-modal cho mắt/miệng/đầu; với một cameraRGB nên mô tả chính xác là hợp nhất nhiều tín hiệu thị giác. Dữ liệu478landmarks không phải68; GRU không phải LSTM; RLDD không phải NTHU. Bổ sung bảng khác biệt và lý do, trao đổi GVHD về cập nhật phạm vi/dataset/phương pháp; không tự thay bản được duyệt. Hạng mục quantization vẫn cần benchmark nếu muốn tuyên bố hoàn thành tối ưu hóa; không lấy tham số ít làm bằng chứng quantization đã làm.

## Sản phẩm kế tiếp cần có
1. Baseline nhìn lệch+state machine+âm thanh thật và test thời gian.
2. Hướng dẫn calibration, protocol thu/gán nhãn, một bộ pilot đã chia theo người.
3. Module phone-use và bằng chứng kiểm thử, hoặc ghi minh bạch chưa hoàn thành.
4. Demo thống nhất ba nhánh, log lý do cảnh báo, không dùng score0–100 như xác suất.
5. Bảng benchmark, báo cáo giới hạn và clip2phút đúng yêu cầu thuyết minh.

## Nguồn nghiên cứu
- Bản thuyết minh D:/hard/ThuyetMinhDeTai_fin.docx, mục12–16.
- SynDD2 bài báo gốc: https://arxiv.org/abs/2204.08096
- DMD repo tác giả: https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset
- DMD bài báo gốc2020: https://arxiv.org/abs/2008.12085
- Drive&Act ICCV2019: https://openaccess.thecvf.com/content_ICCV_2019/html/Martin_DriveAct_A_Multi-Modal_Dataset_for_Fine-Grained_Driver_Behavior_Recognition_in_ICCV_2019_paper.html
