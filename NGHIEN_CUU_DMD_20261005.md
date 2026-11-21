# Nghiên cứu DMD cho toàn bộ hệ thống trước khi tải

Ngày: 05/10/2026. Phạm vi: buồn ngủ, hướng nhìn, hành vi mất tập trung; không ưu tiên riêng radio. Chưa tải video hoặc train DMD.

## Nguồn và mức xác minh

Đã đọc ba tài liệu người dùng cung cấp: Gaze-related Material (RGB), Drowsiness-related Material (RGB), Distraction-related Material (RGB), cùng ghi ngày 14/05/2026. Đã đối chiếu README chính thức và tiêu chí annotation trên Wiki. Chưa có danh mục file tải, kích thước từng gói, JSON mẫu hay video mẫu; chưa thể xác nhận đầy đủ nhãn và số người thực tế của từng phần.

Nguồn chính thức:
- https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset
- https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/wiki/DMD-gaze-related-action-annotation-criteria
- https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/wiki/DMD-distraction-related-action-annotation-criteria
- https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/tree/master/exploreMaterial-tool

## Ba phần dữ liệu

| Phần | Session | Nội dung và nhãn theo hướng dẫn | Camera ưu tiên |
|---|---|---|---|
| Gaze & Hands | s6 | 9 vùng nhìn và not_valid; chớp mắt; tay trên vô lăng, chuyển giao tay, chuyển động tay, che khuất | Face RGB; Body nếu cần đánh giá bằng camera toàn cảnh |
| Distraction | s1, s2, s3 | 14 nhãn hành vi kể cả Unclassified; nhìn đường/không nhìn đường; tay, nói chuyện, đồ vật, che khuất | Body RGB; Face để học hướng nhìn trong hành vi liên tục |
| Drowsiness | s5 | mắt mở/đóng/đang mở/đang đóng, chớp mắt, ngáp có/không che tay, che khuất | Face RGB |

s1 được quay khi lái thật: lái bình thường, với sang bên, radio, uống nước, nói với hành khách. s2 là xe đứng yên, diễn lái: có điện thoại/nhắn tin hai bên cùng nhiều hành vi khác. s3 là với ra ghế sau. s5 diễn dấu hiệu buồn ngủ trong xe đứng yên; không phải trạng thái buồn ngủ tự nhiên được đo độc lập. s6 nhìn các vùng theo yêu cầu, sau đó làm các hoạt động tay.

Nhãn hành vi Distraction: Safe Driving, Texting (Right), Phonecall (Right), Texting (Left), Phonecall (Left), Radio, Drinking, Reach Side, Hair and Makeup, Talking to passenger, Reach Backseat, Change Gear, Stand Still-Waiting, Unclassified. Tên chuỗi thực tế cần kiểm kê từ JSON; không hardcode dựa trên cách viết trong hướng dẫn.

## Khác biệt giữa bản lịch sử và bản hiện hành

Hướng dẫn vẫn giữ nhiều đoạn mô tả bản gốc: 37 người, simulator, IR/Depth, có câu nhắc s4; thông báo sửa đổi và README hiện tại cho biết chỉ RGB trong xe thật còn được phát hành. Danh sách người hiện được cho phép gồm 1, 5, 6, 7, 9, 10, 13, 14, 23, 28, 29, 33, 36, 37. Không suy ra mỗi người đều có đủ mọi session/camera/nhãn. Không dùng số liệu lịch sử làm số liệu bộ train thực tế.

## Cấu trúc model đề xuất

Giữ các checkpoint hiện tại làm đối chứng, xây ba nhánh rồi hợp nhất cảnh báo:

1. Nhánh hành vi: ảnh Body RGB → MobileNetV3 hoặc backbone nhỏ → phân loại hành vi. So sánh khởi tạo ImageNet và chuyển học từ checkpoint State Farm. Giữ riêng lớp Reach Side/Reach Backseat/Change Gear/Waiting; thay hoặc ánh xạ lớp đầu ra có kiểm chứng. Không nạp thẳng classifier 10 lớp thành 14 lớp.
2. Nhánh hướng nhìn: Face RGB/crop mắt-mặt → model vùng nhìn. s6 học phân biệt 9 vùng; s1–s3 đánh giá nhìn đường trong hoạt động liên tục khi có annotation tương ứng. Head pose hiện tại là baseline, không phải nhãn gaze chuẩn. Chỉ góc đầu có thể thiếu thông tin khi mắt di chuyển mà đầu ít đổi.
3. Nhánh buồn ngủ: giữ GRU RLDD; dùng s5 học/đánh giá sự kiện mắt và ngáp sau khi định nghĩa nhãn. Không tự động gán mọi frame s5 là DROWSY, không ghép sự kiện mắt đóng trực tiếp với nhãn buồn ngủ cấp video RLDD. Nếu fine-tune model nhị phân, cần protocol ánh xạ nhãn và bộ đánh giá phù hợp riêng.

Tầng cảnh báo dùng xác suất, chất lượng quan sát, thời gian duy trì và phục hồi. Không có nhãn không đồng nghĩa lái an toàn. Unclassified/not_valid/che khuất phải được xử lý thành loại bỏ khỏi loss thích hợp hoặc UNKNOWN, không thành SAFE. Giai đoạn đầu dùng ba nhánh giúp kiểm chứng rõ; mạng nhiều đầu dùng chung backbone là thử nghiệm sau khi pipeline nhãn ổn định.

Nếu demo chỉ có một webcam, train và đánh giá theo đầu vào có thể tái hiện: toàn cảnh thân trên cho hành vi, crop mặt từ cùng ảnh cho gaze/buồn ngủ. DMD Face và Body là hai camera khác nhau; model nhiều camera không mặc nhiên chạy tương đương trên một webcam. Cần kiểm tra độ phân giải mặt và góc nhìn; không coi crop từ Body tương đương Face cận cảnh.

## Các điểm dễ làm sai

- Nhãn thuộc nhiều tầng, có thể cùng tồn tại. Dùng loss/mask riêng cho từng nhiệm vụ; không đưa toàn bộ vào một softmax.
- Wiki định nghĩa Looking at the road gồm nhìn gương/cửa sổ phục vụ lái. Không gán mọi yaw lớn hay mọi vùng khác front là mất tập trung. Infotainment là vùng nhìn, Radio là hành vi thao tác; hai nhãn không tương đương.
- not_valid ở s6 còn xuất hiện khi thực hiện bài tập tay, không chỉ khi mắt bị che.
- s6 có thứ tự vùng nhìn cố định; không cho model dùng thời điểm tuyệt đối/ID session để đoán nhãn theo kịch bản. Đánh giá chuyển sang s1–s3 và webcam.
- Annotation được làm trên mosaic đồng bộ; camera có offset và tốc độ khung hình khác ban đầu. Hướng dẫn nêu Body 29.98 FPS, Face/Hands 29.76 FPS, Body được chuyển về 29.76. Phải kiểm tra video thực tế và metadata đồng bộ trước khi map frame annotation sang camera. Không tự giả định cùng frame index hoặc ép về 30 FPS.
- JSON OpenLABEL: đọc actions/type/frame_intervals và/hoặc frames; kiểm tra phiên bản schema, điểm đầu-cuối khoảng, coverage, chồng nhãn trong cùng tầng. Nhãn ở hai tầng khác nhau đồng thời là hợp lệ. Kiểm tra trực quan các mốc đầu/giữa/cuối và ranh giới hành vi.
- Nhãn Objects in scene không mặc nhiên cung cấp bounding box để train YOLO. Chỉ chọn detector khi xác minh annotation không gian thực sự có trong file tải.

## Kế hoạch tải theo phạm vi toàn hệ thống

Đầu tiên lấy danh sách file, kích thước, annotation JSON, metadata đồng bộ và README của cả ba phần nếu cổng cho tải riêng. Lấy một session mẫu của mỗi phần để kiểm tra pipeline, không dùng mẫu ít người để kết luận chất lượng model.

Gói phục vụ toàn hệ thống sau khi pilot đạt:
- s1–s3: Body RGB + Face RGB + JSON và metadata đồng bộ.
- s5: Face RGB + JSON và metadata đồng bộ.
- s6: Face RGB + JSON và metadata đồng bộ; thêm Body nếu cần train gaze trên camera toàn cảnh giống webcam.
- Hands RGB chỉ thêm khi phát triển nhánh tay/vô lăng hoặc đầu vào thực tế có camera tương ứng. Mosaic lấy mẫu để kiểm tra đồng bộ, không dùng làm input huấn luyện mặc định.

Nếu cổng chỉ cung cấp archive lớn gộp các camera, việc chỉ cần Face/Body không đảm bảo giảm dung lượng tải. Cần xem danh sách gói trước khi chọn. Không tải simulator/IR/Depth từ bản sao cũ.

Ổ D khi kiểm tra còn 35,050,393,600 byte (~32.64 GiB). Chưa biết dung lượng DMD hiện hành. Dự toán đỉnh dung lượng phải cộng archive giữ lại + video giải nén + cache + output + phần trống dự phòng. Không bung toàn bộ frame 720p thành PNG; đọc video tuần tự, cache feature cho GRU hoặc ảnh/clip đã giảm kích thước phục vụ CNN. Tải/xử lý theo nhóm nếu dung lượng hạn chế, nhưng chốt split theo người trước khi sampling.

## Chia dữ liệu và đánh giá

Một manifest dùng chung cho toàn DMD: subject, session, lần quay/sáng-chiều, camera, file, nhãn, khoảng thời gian, split. Mọi session/camera/lần quay của cùng người thuộc cùng split, kể cả giữa ba phần. Sau inventory mới quyết định chia cụ thể; với ít người cần báo cáo từng người và độ bất định. Không chia ngẫu nhiên các frame hoặc clip chồng lấn.

Chỉ chọn model/ngưỡng bằng validation. Test giữ nguyên tới khi khóa; không nhập tập test đã xem vào train. So sánh các model trên cùng người/split của DMD; không so trực tiếp 77.83% F1 State Farm với F1 DMD như một mức tăng chất lượng.

Hành vi: macro-F1, precision/recall từng lớp, confusion matrix, từng người. Gaze: F1 vùng nhìn và nhìn đường/không nhìn đường theo semantics công bố. Buồn ngủ: sự kiện mắt/ngáp theo nhãn thực tế. Hệ thống cảnh báo: event recall, báo nhầm/giờ trên đoạn bình thường, độ trễ cảnh báo, độ trễ xử lý và FPS. DMD không tự chứng minh nhận biết mất tập trung nhận thức khi người vẫn nhìn thẳng.

## Điều kiện sử dụng và bước tiếp theo

Tài liệu quy định dùng học thuật, CC BY-NC-ND 4.0, yêu cầu ghi nguồn và hạn chế phân phối dữ liệu đã biến đổi. Không mặc định phát hành công khai frame/cache/dataset dẫn xuất lên Kaggle. Việc dùng dịch vụ cloud và chia sẻ output phải phù hợp điều khoản thực tế của cổng tải.

Bước tiếp theo cần danh sách archive và kích thước ở ba cổng, cùng ít nhất một JSON mẫu và metadata đồng bộ để chốt bộ đọc dữ liệu. Sau đó mới chuẩn bị notebook audit → prepare → train tương ứng. Chưa cần tải cả ba phần đầy đủ để bắt đầu kiểm tra.
