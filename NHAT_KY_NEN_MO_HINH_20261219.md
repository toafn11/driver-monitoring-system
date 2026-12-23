# Nhật ký nén mô hình, 19/12/2026

Mục tiêu 4 của thuyết minh: quantization và pruning. Đối tượng là ba checkpoint ResNet18 đã khóa (seed 43). Các checkpoint gốc không bị thay đổi.

## Quantization INT8: đã xong
- Quantization tĩnh phần ResNet18 bằng PyTorch FX, onednn; đầu phân loại giữ float32. Hiệu chỉnh bằng 256 ảnh train mỗi nhánh, chia đều theo lớp.
- Tiêu chí đặt trước khi đo: macro-F1 validation giảm không quá 1 điểm. Cả ba nhánh đạt. Test chỉ chạy sau đó, một cấu hình duy nhất.
- Bản float32 đo lại trên máy trùng với điểm validation đã khóa.

| Đầu ra | Validation gốc | Validation INT8 | Test gốc (đã công bố) | Test INT8 |
|---|---:|---:|---:|---:|
| Vùng nhìn | 79,56 | 79,80 | 84,22 | 83,21 |
| Mắt | 97,92 | 98,30 | 96,95 | 96,91 |
| Ngáp | 91,03 | 90,93 | 84,28 | 84,18 |
| Hành vi | 82,37 | 82,77 | 77,96 | 78,16 |

Đơn vị: macro-F1 (%). Vùng nhìn giảm 1,01 điểm trên test (607 ảnh); tiêu chí chỉ áp dụng cho validation, không chỉnh lại theo test.

| Nhánh | Dung lượng | CPU 1 luồng, trung vị | CPU 4 luồng, trung vị |
|---|---:|---:|---:|
| Vùng nhìn | 44,8 → 11,3 MB | 100,8 → 24,3 ms | 44,3 → 13,2 ms |
| Mắt/ngáp | 44,8 → 11,3 MB | 51,7 → 11,9 ms | 24,8 → 6,7 ms |
| Hành vi | 44,8 → 11,3 MB | 54,3 → 12,3 ms | 23,3 → 6,8 ms |

Đo trên i5-11400H, mỗi lần một ảnh, chỉ tính mạng. FPS toàn hệ thống và bản INT8 trong demo: xem các mục phía dưới.

## Pruning: đã train lại và đánh giá
Cắt kênh theo chuẩn L1 bên trong mỗi khối, hiệu chỉnh lại BatchNorm, fine-tune trên Kaggle (seed 43). Sáu checkpoint khớp hash; điểm validation của ba bản 30% được chạy lại trên máy và trùng với Kaggle. Tiêu chí như INT8: macro-F1 trung bình trên validation giảm không quá 1 điểm. Không chạy test cho các bản không đạt.

| Đầu ra | Validation gốc | Cắt 30%, chưa train lại | Cắt 30%, train lại | Cắt 50%, train lại |
|---|---:|---:|---:|---:|
| Vùng nhìn | 79,56 | 15,28 | 81,86 | 62,17 |
| Mắt | 97,92 | 66,32 | 99,37 | 97,34 |
| Ngáp | 91,03 | 73,50 | 89,22 | 84,60 |
| Hành vi | 82,37 | 22,34 | 79,11 | 78,10 |

Đạt: vùng nhìn 30% và mắt/ngáp 30% (trung bình 94,48 → 94,30). Không đạt: hành vi ở cả hai tỷ lệ, mọi bản 50%.

| Đầu ra | Test gốc | Test cắt 30% | Validation cắt 30% + INT8 | Test cắt 30% + INT8 |
|---|---:|---:|---:|---:|
| Vùng nhìn | 84,22 | 85,01 | 82,23 | 84,99 |
| Mắt | 96,95 | 91,99 | 99,58 | 91,94 |
| Ngáp | 84,28 | 84,09 | 88,83 | 84,06 |

Mắt giảm khoảng 5 điểm trên test: mắt mở bị nhận thành mắt nhắm tăng từ 49 (INT8 không cắt) lên 174 trên 4.703 ảnh, nên có nguy cơ cảnh báo sai.

## Lựa chọn (cập nhật sau khi đo FPS)
INT8 cho cả ba nhánh, tổng khoảng 134 → 34 MB.
- Vùng nhìn: ban đầu chọn cắt 30% + INT8, nay đổi sang INT8. Bản cắt 30% làm tín hiệu nhìn lệch trên validation khác bản gốc ở 13,1% ảnh (INT8: 0,2%) và không tăng FPS rõ rệt. Muốn dùng phải đánh giá lại ngưỡng cảnh báo. Số liệu: `gaze_signal_check.json`.
- Mắt/ngáp: không dùng bản cắt tỉa, quyết định có tham khảo test.
- Hành vi: pruning không đạt validation.

Pruning mới chạy một seed; phần tăng ở vùng nhìn có thể do train thêm.

## Độ trễ cuối, đo khi máy rảnh
CPU i5-11400H, mỗi lần một ảnh, chỉ tính mạng, trung vị. Đây là số dùng trong báo cáo, thay cho bảng độ trễ INT8 ở trên.

| Nhánh | Bản | 1 luồng (ms) | 4 luồng (ms) |
|---|---|---:|---:|
| Vùng nhìn | Gốc | 108,3 | 47,8 |
| Vùng nhìn | INT8 | 23,0 | 12,9 |
| Vùng nhìn | Cắt 30% | 88,9 | 38,2 |
| Vùng nhìn | Cắt 30% + INT8 | 18,4 | 10,5 |
| Mắt/ngáp | Gốc | 59,7 | 31,5 |
| Mắt/ngáp | INT8 | 11,7 | 8,1 |
| Mắt/ngáp | Cắt 30% | 48,8 | 23,6 |
| Mắt/ngáp | Cắt 30% + INT8 | 9,4 | 7,0 |
| Hành vi | Gốc | 66,2 | 28,7 |
| Hành vi | INT8 | 14,5 | 8,7 |

Lượt đối chứng: `speed_repeat.json`; tỷ lệ tăng tốc gần nhau. Đo bằng `tools/time_compressed.py`.

## FPS toàn hệ thống trên video
Vòng lặp của `driver-monitoring-results/demo.py`, CPU 4 luồng, 2 video DMD validation (người 5 và 29) 1280x720, 140 khung hình mỗi phương án. Không gồm webcam, cửa sổ hiển thị, âm thanh. Chrome đang mở trong lúc đo.

| Phương án | Chỉ mặt | Đủ ba nhánh | Đủ ba nhánh, đo lại |
|---|---:|---:|---:|
| Gốc | 8,7 | 5,8 | 6,3 |
| INT8 | 17,1 | 12,7 | 12,2 |
| INT8, vùng nhìn cắt 30% | 17,1 | 14,4 | 11,8 |

Công cụ: `tools/measure_system_fps.py` (có `--camera`, chưa chạy thử với webcam).

## INT8 trong demo
`driver-monitoring-results/demo.py` tự dùng INT8 trên CPU khi có `models/int8`; `--precision float32` để quay lại bản gốc. 34 kiểm thử đạt.
So với bản gốc trên 3 video của người 5 (validation), 950 mẫu: danh sách cảnh báo trùng ở 949 mẫu; một cảnh báo mắt nhắm đến trễ 0,1 giây. Chưa chạy lại đánh giá sự kiện trên 21 video test với INT8.

## Còn lại
- Chưa đo FPS bằng webcam.
- Demo INT8 đã ở nhánh `main` (commit 9f4089a) và Release v1.1.0 của `driver-monitoring-results`; đã tải thử từ GitHub và kiểm tra đạt.

## File
- `training/compress.py`, `tools/export_int8.py`, `tools/build_prune_notebook.py`, `tests/test_compress.py` (5 test đạt).
- `exports/int8_v1/`: manifest của ba file TorchScript INT8 (tải tại Release v1.1.0 của `driver-monitoring-results`). `exports/model_goc_de_cat_tia.zip`: input cho Kaggle.
- `exports/prune30_v1/`: manifest của checkpoint cắt 30% và bản INT8 (file trọng số giữ tại máy). `tools/export_pruned.py`, `tools/time_compressed.py`.
- `reports/compression_20261219/`: số liệu gốc, gồm kết quả Kaggle trong `kaggle_pruning/`.

## Lưu ý
Thư mục `E:\dmd_prepared\dmd_1_gaze_faceeyes_v1` không khớp hash lúc train (khác tên session). Bản đúng là file ZIP cùng tên.
