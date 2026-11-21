# Tải DMD tuần tự từ ba email

Thư mục script: D:\hard\dmd_download
Đích dữ liệu: E:\dataset

## Thứ tự

- Mail 1 (Gaze): File 5 → 14, vào E:\dataset\1.
- Mail 2 (Drowsiness): File 1 → 13, vào E:\dataset\2.
- Mail 3 (Distraction): File 1 → 14, vào E:\dataset\3.
- Mỗi file tải xong sẽ giải nén trước khi tải file tiếp theo. Archive đã chứa dmd/... nên giải nén thành E:\dataset\<nhóm>\dmd, không lồng thêm dmd/dmd.
- Không tải lại File 1–4 của mail 1. Sau hàng đợi, script kiểm tra/giải nén các archive 1–4 còn lưu tại chỗ; nếu archive không còn thì giữ nguyên dữ liệu đã giải nén và ghi rõ chưa xác minh.

## Chạy và theo dõi

Nhấp đúp START_DOWNLOAD.cmd để chạy trong terminal. Script dùng Python sẵn có của dự án, không cần cài thêm thư viện. Nếu đã có một bản chạy nền thì đừng mở thêm; khóa tiến trình sẽ chặn chạy trùng.

Xem tiến độ trong PowerShell:

```powershell
Get-Content -LiteralPath 'E:\dataset\download_dmd.log' -Tail 20 -Wait
```

Đóng cửa sổ xem log không dừng tiến trình tải nền. download_status.json là trạng thái gần nhất.

Nếu chạy trực tiếp bằng START_DOWNLOAD.cmd: Ctrl+C để dừng. Mở lại cùng file để tiếp tục; file .part giữ phần đã tải, .extracted.json đánh dấu giải nén hoàn tất. Không đổi tên các file phụ này khi đang chạy. Không chạy tải Chrome song song nếu muốn giữ đúng một luồng tải.

Nếu agent đã khởi chạy nền, PID được lưu trong D:\hard\dmd_download\downloader.pid. Muốn dừng bản chạy nền, kiểm tra PID/tên tiến trình trong Task Manager trước khi kết thúc; sau đó dùng START_DOWNLOAD.cmd để tiếp tục có terminal.

## Tính năng

- Một kết nối tải dữ liệu tại một thời điểm; retry tối đa 6 lần khi lỗi mạng.
- Resume bằng HTTP Range và ETag; nếu server trả toàn file sẽ tải lại riêng file dở.
- In phần trăm, dung lượng, tốc độ và ETA từng file khoảng 5 giây/lần.
- Kiểm tra dung lượng trống và giữ dự phòng 2 GiB; dừng nếu không đủ.
- Kiểm tra gzip CRC khi giải nén, SHA256 archive để nhận diện lần giải nén; không có checksum do nhà phát hành cung cấp để đối chiếu.
- Chặn đường dẫn thoát thư mục, symlink và file đặc biệt trong archive.
- File đã có được so nội dung trước khi bỏ qua; khác nội dung thì dừng, không ghi đè.
- Giữ nguyên archive sau giải nén; không tự xóa dữ liệu.

## Link hết hạn

Theo chữ ký URL hiện có: mail 1 hết hạn khoảng 20:23:28 ngày 06/10/2026 giờ Việt Nam; mail 2 khoảng 13:43:48 và mail 3 khoảng 13:44:10 ngày 07/10/2026. Nhà cung cấp có thể từ chối sớm hơn. Nếu gặp 403 hoặc link hết hạn, xin lại mail và cập nhật URL tương ứng trong links.private.json; giữ nguyên tên file để resume.

links.private.json chứa link truy cập riêng có thời hạn. Giữ cục bộ, không đưa lên GitHub hoặc chia sẻ công khai. Script/log không in link có chữ ký.

## Kiểm tra đã thực hiện

8 kiểm tra tự động đã đạt: chia hàng đợi, resume, server bỏ qua Range, giải nén chạy lại, CRC lỗi, file xung đột, chặn traversal và symlink. Đã xác nhận phản hồi HTTP 206 ở link đầu sẽ tải của mỗi mail. Việc tải/giải nén toàn bộ chỉ hoàn tất khi log ghi ALL QUEUED DOWNLOADS AND EXTRACTIONS COMPLETE.
