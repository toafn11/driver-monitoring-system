# Xây dựng hệ thống AI nhận diện trạng thái buồn ngủ hoặc mất tập trung của tài xế

Bản khung báo cáo nghiên cứu THS2026-77. Cập nhật 03/10/2026. Nội dung có số liệu bên dưới là đã đo; ô CHƯA CÓ phải bổ sung bằng thực nghiệm, không thay bằng dự đoán hoặc unit test.

## Tóm tắt
Bài toán: phát hiện dấu hiệu buồn ngủ và nhìn lệch kéo dài trong môi trường mô phỏng, cảnh báo tài xế. Phương pháp hiện thực: MediaPipe camera-v2, đặc trưng hình học theo thời gian, GRU12 cho buồn ngủ, baseline head-pose được hiệu chỉnh và máy trạng thái cho nhìn lệch. Đã train/đánh giá RLDD, có báo cáo held-out test. Nhánh nhìn lệch chưa có đánh giá trên người thật; phone-use chưa hoàn thành. Điền kết quả pilot và kết luận giới hạn sau khi chạy đủ.

## Chương 1 Giới thiệu và phạm vi
1.1 Bối cảnh và bài toán (trích nguồn có kiểm chứng, không lặp thống kê tai nạn không có nguồn).
1.2 Mục tiêu của thuyết minh và tiêu chí đo được: buồn ngủ, hướng nhìn, điện thoại, cảnh báo, latency/FPS.
1.3 Phạm vi lab/cabin giả lập, cameraRGB, không triển khai trên xe thật/phần cứng nhúng.
1.4 Đóng góp: pipeline timestamp và chia theo người; ablation12/20; cảnh báo theo thời lượng có trạng tháiUNKNOWN; protocol khóa ngưỡng.
1.5 Bảng thay đổi: 68→478landmarks; CNN/LSTM dự kiến→GRU; NTHU dự kiến→RLDD. Ghi lý do thực tế và xin ý kiến GVHD, không tự coi được phê duyệt.

## Chương 2 Cơ sở lý thuyết và nghiên cứu liên quan
2.1 Buồn ngủ, visualdistraction, hành vi phụ và mất tập trung nhận thức: phân biệt phạm vi quan sát.
2.2 EAR/MAR/PERCLOS, camera-axis yaw/pitch/roll; giới hạn ánh sáng/góc/kính.
2.3 GRU, attention pooling, train-only normalization, regularization.
2.4 Threshold, calibration, persistence, hysteresis, cooldown, UNKNOWN.
2.5 Dataset RLDD/NTHU/SynDD2/DMD: đối tượng, nhãn, ngày xuất bản, license và giới hạn; dữ liệu chưa tải phải ghi chưa sử dụng.
2.6 Tối ưu hóa: dynamicquantization; lý do không bảo đảm giảm latency.
Nguồn đã khảo sát: https://arxiv.org/abs/2204.08096 ; https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset ; https://pytorch.org/blog/quantization-in-practice/ . Hoàn thiện danh mục tài liệu và kiểm tra các trích dẫn trong thuyết minh trước khi nộp.

## Chương 3 Dữ liệu và phương pháp
### 3.1 RLDD thực sự sử dụng
122video,60người,hai nhãn ALERT/DROWSY; loại trạng thái trung gian khỏi thí nghiệm này. Train36người43374window;validation12người15005window;test12người15226window. Trích10FPS,cửa sổ40frame,stride10; raw9→20cột. 1772window bị loại do kiểm tra chất lượng. Không coi nhãnALERT là luôn tập trung.
Mô tả: kiểm tra decode tuần tự khi seek lỗi, xác minh timestampFFprobe, sửa duy nhất ngoại lệ timestamp đã kiểm chứng, cacheprovenance, ngưỡngvalid80%,gapmissing≤0,2s. Các cửa sổ chồng lặp không phải mẫu độc lập.
### 3.2 Dữ liệu nhìn lệch
CHƯA CÓ: số người, phiên, điều kiện sáng/kính,camera,bảng nhãn/onset/offset,reviewer,sơ đồ split. Ghi rõ kịch bảnFORWARD/GLANCE/AWAY/UNKNOWN và không dùng dự đoán để gán nhãn.
### 3.3 Cấu hình model
Đối chứnghidden64/dropout.2/lr.001/weightdecay.001; regularizedhidden32/dropout.4/lr.0003/weightdecay.01. Seed42/43/44. Cấu hình đổi nhiều tham số cùng lúc: không khẳng định đóng góp riêng từng tham số.
### 3.4 Chọn model và ngưỡng
Chọn GRU12 regularizedseed43 bằng validation;quét.05–.95bước.01 tối đamacroF1;khóa.45 trước test. Không chỉnh tiếp theo test.
Nhìn lệch: sweep27cấu hình trên validation;khóa trước test khácngười. CHƯA CÓ số liệuquét.

## Chương 4 Thiết kế và hiện thực hệ thống
4.1 Sơ đồ: Camera/timestamp → MediaPipe → nhánhbuồn ngủ + nhánhhead-away → UI/log/âm thanh. Phone-use là phần chưa triển khai; dùng nét đứt trong sơ đồ, không vẽ như module hoạt động.
4.2 Sơ đồ head-away: CALIBRATING/NORMAL/PENDING/WARNING/RECOVERY/UNKNOWN; quy tắc reset/cooldown.
4.3 Giao diện: nhãn lýdo, thời gian, calibration, trạng thái chất lượng; NORMAL không phải chứng nhận an toàn.
4.4 Tệp checkpoint/threshold/hash, không đổi preprocessing. Giữ replay/test và live dùng cùng module.
4.5 Module thu/gán nhãn và audit; không ghi/hỗn nhập test trong selection.
4.6 Âmthanhworker và logAPI; phân biệt enqueue/API/âm thanh vật lý.
4.7 Unit/integrationtest dùng dữ liệugiả chỉ kiểm tra logic.

## Chương 5 Thực nghiệm và thảo luận
### 5.1 Thiết lập
Ghi thiết bị/runtime/batch/thread/seed/FPS; sourceJSON và commit. Thí nghiệmKaggle CUDA khác benchmarkCPUlocal; không gộp cùng một cấu hình máy.
### 5.2 Ablation trên validation
| Cấu hình | Macro-F1 trung bình3seed | Recallbuồn ngủ trung bình |
|---|---:|---:|
|Baseline12|69,62%|63,96%|
|Baseline20|66,77%|64,69%|
|Regularized12|75,08%|73,44%|
|Regularized20|72,24%|69,75%|
Nguồn: reports/validation20/summary.json và results.json. Bổ sung độ lệch chuẩn từ nguồn; không suy ra statisticalsignificance từ3seed.
### 5.3 Kết quả đã khóa
| Tập | Ngưỡng | Macro-F1 | RecallDROWSY | FPRtrêncửa sổALERT |
|---|---:|---:|---:|---:|
|Validation|.45|77,49%|81,93%|26,96%|
|Test|.45|61,96%|70,99%|46,74%|
Nguồn: reports/locked_test20/val_metrics.json,test_metrics.json. Confusionmatrix test [[3934,3452],[2274,5566]]. Thảo luận chênhlệch theo người và domain; không khẳng định nguyên nhân khi chưa xem video.
### 5.4 Nhìn lệch và cảnh báo
CHƯA CÓ: sốTP/FP/FNevent;precision/recall/F1;FP/giờ;thời gianâm tính;latencyp50/p95;UNKNOWN;theo người;defaultvsselected. Báo cáo eventmatching quy tắc mộtTPmỗiAWAY, cảnh báolặp táchriêng.
### 5.5 Webcam
Smoke đã có:30,03s/295mẫu/9,82FPS/0face/0prediction. Không dùng dòng này làm minh chứng nhận diện thành công. Bổ sung phiên có mặt và nhãn thật, APIbeep và kiểm tra nghe.
### 5.6 Tối ưu hóa
| Mô hình | ValF1 | Statebytes | Medianmodelms | P95modelms |
|---|---:|---:|---:|---:|
|FP32|77,4865%|26559|.8805|.9992|
|INT8dynamic|77,4465%|12973|1.6742|1.8291|
Nguồn: reports/quantization_20261003/benchmark.json. Batch1,1thread,200mẫu sau20warmup;chỉmodel,không phảiend-to-end. GiữFP32 vì INT8 chậm hơn;khôngsửa checkpoint.
### 5.7 Hạn chế
Tập người nhỏ;windowchồnglặp;đãchọnnhiềucấu hình trênval;test chỉmộtsplit;landmarkproxy;phone-usechưacó;ngưỡnghead-awaychưađượckiểm chứng;FPSkhông đủ chứng minh cảnh báokịpthời.

## Chương 6 Kết luận và hướng phát triển
Nêu chính xác phầnđãlàm/phầnchưađạt. Hướngpháttriển: dữ liệuđịaphương,theo người,phone-handinteraction,đánhgiáđộc lập,đoend-to-end. Không kết luận sảnphẩmantoànđãsẵnsàng chỉ từunit tests/demo.

## Phụ lục
A.Lệnh tái lập và dependency versions.
B.Schema feature20 và lớpmodel12/20.
C.Checkpointhash,thresholdlock,manifest/split.
D.Protocolthu/gán nhãn, consent và nơi lưu riêng.
E.Danh sáchtests, phạm vi và giới hạn.
F.Kịch bản video≤2phút:10sgiới thiệu,20scalibration/nhìntrước,20sliếcngắn,25snhìn lệchcảnh báo,15smấtmặt,20sbảngkết quả/giới hạn,10skết.

## Danh mục hình bảng cần hoàn thiện
Hình1pipeline;hình2state machine;hình3split-theo người;hình4confusionmatrix held-out;hình5UIcảnh báo cótimestamp.
Bảng1dataset;2model/hyperparams;3ablation3seed;4thresholdval/test;5eventshead-away;6latency/FPS/quantization;7testcase chức năng;8đối chiếuthuyếtminh.


## Thí nghiệm bổ sung về mục tiêu recall 90%

Ngày03/10: chỉ phân tích validation sau khi test cũ đã báo cáo, không đánh giá test mới. Cùng GRU12 seed43, ngưỡng0,35774290561676025 đạt recall90,01%, precision70,12%, FPR39,66%, macro-F174,77%. So với ngưỡng0,45: recall81,93%, FPR26,96%, macro-F177,49%. Không triển khai thay ngưỡng mặc định. Recall người kém nhất65,95%; recall tổng không bảo đảm theo từng người. Nguồn: reports/recall90_validation_20261003/analysis.json. Xem báo cáo BAO_CAO_RECALL90.md cùng thư mục kết quả.
