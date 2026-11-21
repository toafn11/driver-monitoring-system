# Tiếp tục dự án trên cloud

1. Đăng nhập ChatGPT bằng tài khoản đang dùng trên laptop/điện thoại.
2. Tạo tác vụ: Work in → Cloud → Select environment → Create environment.
3. Kết nối GitHub, chọn toafn11/driver-monitoring-system.
4. Yêu cầu môi trường đọc CLOUD_HANDOFF.md; cài requirements-kaggle20.txt và kiểm tra unittest.
5. Kiểm tra thiết lập rồi Publish. Đây là bước phải làm qua giao diện tài khoản; chưa được tự động thực hiện từ phiên local.
6. Bắt đầu tác vụ cloud với nội dung bên dưới.

## Nội dung mở đầu
Đọc CLOUD_HANDOFF.md. Tiếp tục dự án driver monitoring bằng tiếng Việt. Chuẩn bị notebook đánh giá test riêng cho checkpoint models/selected20/best.pt; xác minh SHA256 trong selection.json và fingerprint dataset. Dùng processed20_v4 có sẵn trên Kaggle. Không train lại, không chỉnh ngưỡng bằng test, không điều khiển browser. Cung cấp notebook và hướng dẫn thao tác cho tôi.

## Dữ liệu
Repository có mã nguồn, checkpoint đã chọn và báo cáo validation. Dataset processed20_v4 vẫn nằm trên Kaggle. Nếu dataset riêng tư, cần đăng nhập/attach bằng tài khoản Kaggle; không đưa API token vào Git. Giữ GPU training trên Kaggle và kiểm thử webcam trên laptop. Bản local D:\hard vẫn được giữ nguyên, không tự đồng bộ các thay đổi chưa commit/push.
