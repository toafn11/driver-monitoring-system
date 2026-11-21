# Huong dan notebook 04

1. Kaggle: tao notebook, File > Import Notebook, upload kaggle_04_validation20.ipynb.
2. Input: chi attach dataset chua thu muc processed20_v4 (train.npz, val.npz, metadata.json).
3. GPU T4, Internet On. Save Version > Save & Run All.
4. Notebook chay 12 lan: baseline/regularized x 12/20 features x seed 42/43/44.
5. Tai output validation_experiment_* sau khi co complete.json (runs=12).
6. Gui output ZIP de so sanh summary.json va validation.json theo tung nguoi.

Baseline: hidden64, dropout0.2, lr0.001, weight_decay0.001.
Regularized: hidden32, dropout0.4, lr0.0003, weight_decay0.01.
Day la mot thu nghiem cau hinh ket hop, khong tach duoc tac dong tung tham so.
Khong doc hay danh gia test. Khong can trich xuat/ghep du lieu lai.

Chan doan da thuc hien:
- Nguoi 40 va 47: face-valid 100%, khong window bi loai o ca hai nhan.
- EAR/PERCLOS van khac giua ALERT va DROWSY; chua co bang chung loi cache.
- Gaze_mag co dich chuyen trung binh train/val ~0.47 do lech chuan train.
- P99 van toc yaw: train 0.627, val 1.033; pitch: 0.289 vs 0.542.
- Thong ke frame lay moi window thu 10, window chong lap: khong coi la mau doc lap.
- Chua xem video goc: khong ket luan chat luong landmark hay nhan chi tu face-valid.
- 8 cot them gom ca Face_valid; khong phai 8 nang luc doc lap.

Kiem tra: cu phap notebook; smoke test CPU 4 nhanh mot epoch voi du lieu gia,
checkpoint roundtrip va reports thanh cong, khong cung cap test.npz.
Chua chay toan bo thu nghiem GPU tai may local.
