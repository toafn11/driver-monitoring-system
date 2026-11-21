# Model card — Driver System v3

Trạng thái: bản nghiên cứu đã đánh giá trên DMD, không phải sản phẩm cảnh báo an toàn đã chứng nhận. Ngày tổng hợp 08/10/2026.

## Cấu phần khóa

- gaze: seed 43, epoch 7; SHA256 `9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717`.
- drowsiness: seed 43, epoch 6; SHA256 `01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f`.
- distraction: seed 43, epoch 8; SHA256 `bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc`.

Policy SHA256: `1de4f428f9dede0db579b8c491dd5ef63146fd13f73fc4cfdc95b2088320da13`.

Gaze: ResNet18 chia sẻ bộ mã hóa mặt/mắt, 9 vùng nhìn. Mắt/ngáp: ResNet18 hai đầu, close/open và ba lớp ngáp. Hành vi: ResNet18 11 lớp, camera thân. Trọng số model không được cộng/gộp; bộ điều phối tổng hợp tín hiệu theo thời gian.

## Đầu vào, đầu ra

Video RGB không lật gương, mốc thời gian tăng. MediaPipe tìm mặt/mắt; crop vuông 1.4x và letterbox224, mô phỏng JPEG90 cho vùng mặt/thân. Gaze dùng ảnh ghép mặt/mắt 448x224. Nhánh hành vi dùng toàn khung hình thấy thân/tay, bật bằng xác nhận body-visible. Không có cơ chế xác nhận tự động tay/góc quay phù hợp.

Đầu ra gồm xác suất lớp chưa hiệu chuẩn, nhãn, trạng thái thiếu quan sát, cảnh báo và sự kiện bắt đầu/kết thúc. Ngáp được ghi nhưng không dùng độc lập để kết luận buồn ngủ. Mất mặt không được coi là an toàn; mất quan sát reset bằng chứng. Không phát âm thanh hoặc mở webcam tự động.

## Chính sách

Gaze/nhắm mắt dùng cửa sổ thời gian v2; hành vi dùng nhóm điện thoại/khác/nói chuyện với ngưỡng bật-tắt riêng và chống lặp v3. Thông số chính xác nằm trong temporal_final_lock.json. Ngưỡng chọn trên validation 5,13,29, có phát triển lặp lại; kiểm tra để riêng người ở giai đoạn này không phải test độc lập của cả model.

## Đánh giá và giới hạn

Đánh giá cuối theo thời gian: người 7,23,36, 21 video; các người này đã được đánh giá ảnh trước đó. Nhìn lệch 10/10; mắt nhắm kéo dài 21/22; hành vi 91/98. Không ghép thành một chỉ số chung. Phải đọc cùng false starts, vùng chưa rõ nhãn và độ trễ ở BAO_CAO_KET_QUA_CUOI_20261008.md; hành vi có ca trễ gần 39 giây sau mốc tham chiếu.

Bộ ảnh/frame tương quan thời gian; cỡ mẫu người chỉ ba; một người có nhiều video hơn. Các cảnh diễn, camera DMD và annotation suy ra không chứng minh hiệu quả lái xe thực tế hoặc buồn ngủ sinh lý. Không dùng để quyết định an toàn khi lái xe. Chưa xác nhận góc webcam, ánh sáng tối, kính che mắt hoặc hiệu năng trên thiết bị hạn chế. Không dùng kết quả cuối để chỉnh lại policy này.

## Tái lập và bước tiếp theo

kaggle_dmd_temporal_final.ipynb chứa code và lock cho đánh giá cuối. tools/analyze_temporal_final.py chỉ phân tích kết quả, không thay trọng số/ngưỡng. driver_system_candidate_v3.zip chứa bản chạy video. Thu video mới có sự đồng ý của người tham gia, thử khi xe đứng yên/mô phỏng; gán nhãn trước khi xem dự đoán. Xem KE_HOACH_KIEM_CHUNG_VIDEO_MOI.md.
