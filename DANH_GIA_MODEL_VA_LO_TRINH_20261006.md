# Đánh giá model và lộ trình tiếp theo — 06/10/2026

## Kết luận hiện tại

Đã có bằng chứng Gaze học được 9 vùng nhìn trên người giữ lại để test. Distraction có baseline 11 hành vi tương đối ổn định trên validation, nhưng chưa có test. Nhánh buồn ngủ sinh lý RLDD là phần yếu nhất đã được đo test. DMD phần 2 sẽ bổ sung mắt/ngáp, không tự thay thế bài toán buồn ngủ sinh lý. Chưa có điểm số cho toàn hệ thống mất tập trung, chưa có model cảnh báo tổng đã được xác minh.

| Nhánh | Trạng thái | Validation | Test | Giới hạn chính |
|---|---|---|---|---|
| Gaze ResNet18 mặt + mắt, seed43 epoch7 | Đã khóa, có gói suy luận | Macro-F1 79,56% | Macro-F1 84,22%; accuracy 84,84%, 607 ảnh/3 người | Front_right recall 56,06%; người 36 có hai lớp recall 0%; chưa đánh giá cảnh báo |
| Distraction11 ResNet18, seed43 epoch8 | Khóa baseline để test, notebook test đã chuẩn bị | Macro-F1 82,37%; ba seed trung bình 81,69% ±0,95 điểm % | Chưa chạy | Reach_backseat 17/55 đúng; safe_drive bị nhầm 167/1.889 ảnh; thiếu 2 hành vi ngoài phạm vi |
| GRU12/RLDD, ngưỡng 0,45 | Baseline đã khóa | Macro-F1 77,49%; recall 81,93% | Macro-F1 61,96%; recall 70,99%; FPR trên cửa sổ tỉnh 46,74% | Tổng quát hóa còn yếu; cửa sổ chồng lặp, chưa đo cảnh báo/giờ |
| DMD phần 2, ResNet18 mắt/ngáp | Đã chuẩn bị và xác minh 29.583 ảnh cùng notebook train | Chưa train | Chưa chạy | Sự kiện diễn lại, ảnh đơn khó phân biệt opening/closing; không phải nhãn buồn ngủ sinh lý |

Các điểm F1 thuộc các bài toán khác nhau, không được lấy trung bình rồi gọi là accuracy hệ thống. Gaze test tốt hơn validation không chứng minh mọi tài xế mới đều tốt hơn. Không điều chỉnh lại seed/ngưỡng dựa trên test đã mở của Gaze và RLDD.

Distraction seed43 được giữ theo macro-F1 đã dùng; seed44 giảm nhầm safe_drive nhưng bỏ sót texting_right nhiều hơn. Ảnh mẫu validation reach_backseat/reach_side cho thấy tay thường khuất hoặc động tác giống nhau ở ảnh tĩnh. Chưa chứng minh nhãn sai, không sửa nhãn theo dự đoán. Khóa baseline hiện tại để lấy kết quả test trung thực; hướng video/chuỗi là nghiên cứu tiếp theo, cần quy trình đánh giá mới nếu đã dùng test để phân tích.

## Việc có thể chạy ngay trên Kaggle

### A. Test Distraction đã khóa

- Model: `exports/distraction11_locked_seed43.zip` — upload Private.
- Dataset: dmd_3_distraction11_v1 đã upload, không cần upload lại.
- Notebook: `kaggle_dmd_3_distraction_test.ipynb`.
- GPU T4; Internet không bắt buộc. Chạy một lượt, tải ZIP kết quả. Không train lại, không tìm ngưỡng. Kiểm tra hash và đánh giá 6.321 ảnh của người 7/23/36.

### B. Train DMD phần 2

- Dataset: `E:\dmd_prepared\dmd_2_drowsiness_face_v1.zip` sau khi xác minh READY/ZIP hoàn tất.
- Notebook: `kaggle_dmd_2_drowsiness_v2.ipynb`.
- Upload Private, chỉ attach dataset phần 2; GPU T4, Internet On, Save & Run All.
- Ba seed 42/43/44, tối đa 20 epoch; chọn checkpoint theo trung bình macro-F1 của hai head trên validation. Không dùng accuracy của no_yawn để che hiệu quả thấp ở sự kiện ngáp.

Phần 2 có 13 người, không có người 28 trong bản phát hành. Split cùng quy tắc với phần 1/3; 16 video. Lấy mẫu 10 FPS, crop mặt bằng Face Landmarker, full-frame fallback nếu thiếu mặt; giữ nhãn opening/closing/open/close và ngáp có/không che tay. no_yawn suy ra trong khoảng có nhãn mắt hợp lệ nhưng không có nhãn ngáp; đây là giả định về tính đầy đủ của annotation, không phải chứng nhận người đó tỉnh.

### C. Khi nhận kết quả hai notebook

1. Xác minh checkpoint, manifest, dự đoán và điểm số; giữ kết quả test Distraction dù thấp.
2. Với phần 2: xem từng head/lớp/người và giữa seed. Nếu chưa đạt, chỉ điều chỉnh trên train/validation, không xem test để chọn model.
3. Khi chọn được phần 2, mới tạo gói model khóa và notebook test của nó. Chưa có checkpoint phần 2 nên không thể khóa sẵn một model/ngưỡng hợp lệ hôm nay.
4. Đóng gói hai nhánh còn lại với preprocessing, class order, hash, runtime và benchmark như Gaze. Chỉ công bố benchmark đã đo; chưa có benchmark tổng GPU/CPU của mọi nhánh.
5. Ghép API đầu ra chung, rồi thiết kế/đánh giá bộ tổng hợp theo thời gian trên video có nhãn phù hợp. Webcam tiếp tục để sau theo yêu cầu.

## Có thể gộp các model không?

**Có thể thành một hệ thống/API ngay mà không cần train lại các model con.** Một bộ điều phối gọi Gaze trên mặt/mắt, Distraction trên thân người và model mắt/ngáp trên mặt; GRU nhận chuỗi đặc trưng đúng format cũ. Kết quả trả chung nhưng từng model vẫn giữ checkpoint và độ tin cậy riêng. Đây là cách ghép chức năng, không tự làm độ chính xác tăng và chưa phải một mạng neural duy nhất.

```mermaid
flowchart LR
    A[Ảnh hoặc video] --> B[Chuẩn bị đầu vào và thời gian]
    B --> C[Gaze: mặt và mắt]
    B --> D[Distraction: thân người]
    B --> E[Mắt và ngáp: mặt]
    B --> F[GRU: chuỗi đặc trưng]
    C --> G[Kết quả từng nhánh và trạng thái hợp lệ]
    D --> G
    E --> G
    F --> G
    G --> H[Bộ tổng hợp theo thời gian: chưa huấn luyện/kiểm định]
```

**Có thể tạo một mạng nhiều đầu ra, nhưng phải huấn luyện/fine-tune lại.** Hướng phù hợp: encoder mặt/mắt cho gaze và mắt/ngáp, encoder thân người cho hành vi, rồi các head riêng; thêm nhánh chuỗi khi cần thời gian. Dữ liệu không có đầy đủ mọi nhãn ở mọi frame, nên loss phải mask nhãn thiếu, đồng bộ camera và giữ split theo người. Không gán nhãn thiếu thành âm tính. Các head có thể đồng thời đúng: vừa nhìn lệch vừa nhắn tin, nên không gộp tất cả thành một softmax loại trừ nhau.

Hai encoder ResNet18 đã fine-tune riêng có trọng số khác nhau; lấy backbone của model này lắp head model kia hoặc trung bình trọng số không bảo toàn kết quả. Đóng nhiều state_dict vào một file chỉ là đóng gói, không giảm chi phí tính toán. Distillation sang model nhỏ là lựa chọn sau: cần dữ liệu train phù hợp, nhãn/dự đoán teacher và đánh giá riêng, không dùng test để học.

Hiện nên giữ các nhánh độc lập có kiểm chứng, hoàn tất test Distraction và phần 2 trước. Camera face/body của DMD có góc nhìn khác nhau; một mạng chung hay một webcam không tự xóa khác biệt này. Chưa khóa ngưỡng hợp nhất hoặc coi softmax của các model khác nhau là điểm rủi ro có thể cộng trực tiếp.

## Hồ sơ cần giữ cho báo cáo

- Mô tả dữ liệu, nhãn bị loại, split theo người và số mẫu từng lớp.
- So sánh Gaze toàn khung → crop mặt → mặt/mắt, và các seed; phân biệt validation dùng chọn model với test.
- Confusion matrix, recall/F1 từng lớp/tài xế; giới hạn của nhãn mắt/ngáp diễn lại và ảnh hành vi tĩnh.
- Hash checkpoint và preprocessing, runtime/benchmark với điều kiện đo.
- Phần hợp nhất ghi rõ là kiến trúc dự kiến cho đến khi thực sự triển khai và kiểm định; không dùng điểm model con làm kết quả hệ thống.
