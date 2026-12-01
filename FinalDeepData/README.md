# FinalDeepData: bộ dữ liệu Task 3 và code dùng chung

Gói dữ liệu của nhóm cho Task 3 (đọc chuỗi chữ số viết tay). Lịch sử gói:
- đóng gói ngày 22/11/2026;
- thêm bộ v3 (mỗi chuỗi do một người viết) ngày 25/11/2026;
- khoá bộ 60.000 / 10.000 / 10.000 ảnh ngày 01/12/2026.

Gói gồm script sinh ảnh, bộ ảnh v1, v2, v3 và hai file code dùng chung (đọc dữ liệu, tính chỉ số).

**Số liệu Task 1–2** (PM2.5 Hà Nội) không còn nằm trong gói này. Từ 01/12/2026, Task 1–2 dùng dữ liệu và code trong thư mục `task1_2/` ở gốc repo, lấy từ repo của Lam; xem `task1_2/DATA_DICTIONARY.md`.

## Cấu trúc thư mục

```
FinalDeepData/
├── README.md
├── common/
│   ├── data_utils.py                  đọc ảnh, mã hoá nhãn, tăng cường dữ liệu (còn giữ hàm cắt cửa sổ của Task 1–2 cũ)
│   └── metrics.py                     R², NSE, MAE, RMSE theo slide chương 2.1 + chỉ số Task 3
└── task3/
    ├── generate_data.py, check_data.py   nguyên trạng của nhóm (sinh bản v1)
    ├── generate_data_v2.py               sinh bản v2
    ├── generate_data_v3.py               sinh bản v3: mỗi chuỗi do một người viết (BỘ CHÍNH)
    ├── check_writers.py                  đếm số người viết trong từng ảnh của v1, v2, v3
    ├── task3_dataset_lock.json           bộ dữ liệu đã khoá cho mọi lần train sau
    └── data/
        ├── raw/                          mnist.npz + 2 file nhãn mở rộng của QMNIST (mã người viết)
        ├── mnist_sequences_v1/           20.000 / 2.000 / 2.000 ảnh, bản của nhóm, giữ nguyên
        ├── mnist_sequences_v2/           20.000 / 2.000 / 2.000 ảnh, bản khó hơn (chỉ để so sánh)
        ├── mnist_sequences_v3/           20.000 / 2.000 / 2.000 ảnh, mỗi chuỗi do một người viết
        ├── mnist_sequences_v3_big/       60.000 ảnh train; validation và test như v3
        └── mnist_sequences_v3_60k_10k_10k/   60.000 / 10.000 / 10.000 ảnh: bộ đã khoá
```

## Task 3: ảnh chuỗi chữ số viết tay

**Dùng bộ v3.** Ở v1 và v2, mỗi chữ số được lấy từ một ảnh MNIST bất kỳ, nên một chuỗi là chữ của nhiều người: `check_writers.py` chạy lại hai script cũ với đúng seed và cho thấy 0/24.000 ảnh của mỗi bản có mọi chữ số cùng một người viết (trung bình 5,5 người viết mỗi ảnh). Chuỗi số viết tay thật luôn do một người viết, nên theo góp ý của giảng viên nhóm sinh lại bộ v3.

| | v1 (của nhóm, giữ nguyên) | v2 | **v3 (bộ chính)** |
| --- | --- | --- | --- |
| Người viết trong một chuỗi | nhiều người (mỗi chữ số một ảnh MNIST bất kỳ) | nhiều người | **một người** (mã người viết theo QMNIST) |
| Số ảnh train / validation / test | 20.000 / 2.000 / 2.000 | 20.000 / 2.000 / 2.000 | 20.000 / 2.000 / 2.000 (thêm bộ 60.000 ảnh train) |
| Kích thước | cao 32, rộng 80–253 pixel | cao 32, rộng 35–254 pixel | cao 32, rộng 28–256 pixel |
| Khoảng cách chữ số | luôn tách rời (viền đen sẵn của MNIST + khe 0–5 pixel) | cắt sát, khe −3 đến +6 pixel: có lúc chạm hoặc chồng nhẹ | như v2, nhưng mỗi người viết có khoảng cách quen tay riêng |
| Biến dạng | xoay ±6°, cỡ 24–28 pixel | từng chữ số xoay ±10°, nghiêng ±0,35, đổi độ dày nét, cao 18–28 pixel; cả ảnh mờ nhẹ, đổi độ sáng | cùng các phép biến đổi và cùng giới hạn như v2, nhưng cỡ chữ, góc xoay, độ nghiêng, độ dày nét chọn **một lần cho cả chuỗi**, từng chữ số chỉ dao động nhẹ |
| Chia train / validation | theo ảnh MNIST: 48.000 / 12.000 ảnh MNIST-train | như v1 | **theo người viết**: 431 / 108 người viết của MNIST-train |
| Bề rộng ảnh theo độ dài | gần như tách hẳn (3 chữ số: 80–102 pixel; 8 chữ số: 213–253 pixel) | chồng lấn nhiều (3 chữ số: 35–117; 8 chữ số: 107–254) | chồng lấn nhiều hơn (3 chữ số: 28–147; 8 chữ số: 79–256) |

**Mã người viết.** MNIST không cho biết ai viết chữ số nào. Bộ QMNIST (Yadav & Bottou, 2019) đã truy từng ảnh MNIST về tờ mẫu gốc trong NIST Special Database 19 và công bố mã người viết trong file nhãn mở rộng (cột 2). Ảnh QMNIST-train khớp từng ảnh, đúng thứ tự với MNIST-train; 10.000 ảnh đầu của QMNIST-test khớp với MNIST-test. `generate_data_v3.py` tự tải hai file nhãn này vào `data/raw/` (khoảng 1 MB), kiểm tra mã MD5 và kiểm tra nhãn chữ số khớp MNIST trước khi dùng. Mã từ 2100 trở lên là học sinh trung học, nhỏ hơn 2100 là nhân viên Cục Điều tra Dân số Mỹ.

**Cách v3 sinh một ảnh:**
1. Chọn độ dài 3–8 và các chữ số ngẫu nhiên đều như v1, v2, nên nhãn không phụ thuộc người viết.
2. Chọn ngẫu nhiên một người viết trong số những người có đủ mẫu cho các chữ số đó. Chữ số lặp lại (ví dụ hai chữ 7) lấy hai mẫu khác nhau của cùng người.
3. Chọn kiểu chữ cho cả chuỗi, biến đổi từng chữ số, cắt sát nét rồi ghép thành hàng như v2. Chuỗi nào rộng quá 256 pixel thì thu nhỏ cả ảnh cho vừa (56/20.000 ảnh train).

**Chia tập của v3 theo người viết.** MNIST vốn đã tách người viết giữa MNIST-train và MNIST-test. v3 chia tiếp người viết của MNIST-train: 20% số người viết (chọn ngẫu nhiên trong từng nhóm tờ mẫu của NIST) chỉ dùng cho validation.

| Tập | Số ảnh | Người viết | Ảnh MNIST nguồn |
| --- | --- | --- | --- |
| Train | 20.000 | 431 người viết của MNIST-train | 47.790 ảnh |
| Validation | 2.000 | 108 người viết khác của MNIST-train | 12.210 ảnh |
| Test | 2.000 | 276 trong 297 người viết của MNIST-test | 10.000 ảnh |

Không người viết nào xuất hiện ở hai tập, nên validation và test đều là chữ của người mà mô hình chưa gặp khi huấn luyện. Mỗi học sinh trong MNIST-test chỉ viết khoảng 20 chữ số, còn mỗi nhân viên khoảng 100, nên chuỗi test dài thường lấy từ nhân viên hơn (tỷ lệ ảnh của học sinh: 81% ở chuỗi 3 chữ số, 53% ở chuỗi 8 chữ số).

File nhãn của v3 có thêm hai cột: `writer` (mã người viết của cả chuỗi) và `source` (chỉ số các ảnh MNIST đã ghép, từ trái sang phải; train và validation lấy từ MNIST-train, test lấy từ MNIST-test).

Giống nhau ở cả ba bản:
- Chữ trắng trên nền đen, độ dài chuỗi 3–8, 10 chữ số xuất hiện đều nhau.
- Khoảng 10% nhãn bắt đầu bằng số 0.
- Không ảnh MNIST nào được dùng ở hai tập.

**Gợi ý dùng:** huấn luyện và đánh giá trên v3. Bộ v2 chỉ dùng để so sánh với cách ghép cũ.

**Ba điều bắt buộc khi đọc:**
1. Nhãn phải đọc dạng chuỗi: `pd.read_csv(..., dtype={"label": str})`. Đọc thiếu tham số này thì 2.038 nhãn train của v1 mất số 0 ở đầu.
2. Đệm ảnh nền đen bên phải cho đủ 32 × 256, không kéo giãn: kéo giãn làm chữ số béo gầy khác nhau tuỳ độ dài chuỗi.
3. Bộ token của decoder: 0–9 là chữ số, 10 = `<pad>`, 11 = `<bos>`, 12 = `<eos>`.

`load_task3` và `encode_labels` đã làm sẵn cả ba việc:

```python
from data_utils import load_task3, encode_labels, decode_tokens, augment
import numpy as np

X, labels = load_task3("FinalDeepData/task3/data/mnist_sequences_v3", "train")  # (20000, 32, 256) uint8
dec_in, dec_out = encode_labels(labels, max_len=8)   # teacher forcing: <bos> d1..dn / d1..dn <eos>
X_aug = augment(X[:64], np.random.default_rng(0))   # nhiễu + độ sáng, dùng khi huấn luyện
decode_tokens([2, 0, 3, 6, 9, 12])                   # -> "20369"
```

Sinh lại hoặc sinh bộ lớn hơn (chạy trong thư mục `task3`, khoảng 20 giây cho mỗi 24.000 ảnh): `python generate_data_v3.py` (bộ chính) và `python generate_data_v3.py --out data/mnist_sequences_v3_big --train 60000` (60.000 ảnh train; 20.000 ảnh train đầu, validation và test trùng v3). Seed, tham số, số người viết và phiên bản thư viện nằm trong `generation_config.json`. Ảnh chỉ trùng từng pixel khi sinh bằng cùng phiên bản Pillow; bộ trong gói được sinh bằng NumPy 2.5 và Pillow 13.

**Bộ đã khoá (60.000 / 10.000 / 10.000 ảnh).**
- Sinh bằng `python generate_data_v3.py --out data/mnist_sequences_v3_60k_10k_10k --train 60000 --validation 10000 --test 10000`, mất khoảng 75 giây.
- `task3_dataset_lock.json` ghi kích thước, seed, phiên bản thư viện và mã SHA-256 của ảnh và nhãn từng tập. File này cũng lưu đường học đã dùng để chọn lượng train.
- `task3_model.py` mặc định chỉ train trên bộ này.

## Tính chỉ số

```python
import metrics
metrics.regression_report(y_true, y_pred)               # {"R2", "NSE", "MAE", "RMSE"} cho hai dãy số
metrics.digit_level_report(true_strs, pred_strs)        # Task 3, cách B
metrics.numeric_report_by_length(true_strs, pred_strs)  # Task 3, cách A
metrics.sequence_accuracy(true_strs, pred_strs), metrics.cer(true_strs, pred_strs)
```

Không dùng `sklearn.metrics.r2_score` cho cột R²: hàm đó tính 1 − SSE/SST, tức là NSE. R² trong slide là bình phương hệ số tương quan, và `metrics.r2` tính đúng công thức đó.

## Đã kiểm tra những gì

- **Task 3 v1:**
  - Dựng lại 300 ảnh đầu của mỗi tập bằng script của nhóm với cùng seed: giống hệt cả nhãn lẫn từng pixel.
  - Nguồn train và validation không trùng nhau.
  - Xem trực tiếp ảnh mẫu, nhãn khớp hình.
- **Task 3 v2:** đủ 24.000 ảnh, cao 32, rộng không quá 256, không ảnh trống, nhãn khớp cột độ dài, xem trực tiếp ảnh mẫu.
- **Mã người viết:** nhãn chữ số của QMNIST trùng MNIST ở cả 60.000 ảnh train và 10.000 ảnh test; khoảng cách giữa ảnh MNIST và ảnh QMNIST cùng chỉ số rất nhỏ (L2 trung vị 8,7 trên thang 0–255, so với khoảng 2.200 giữa hai ảnh khác nhau cùng chữ số), đúng như README của QMNIST.
- **Task 3 v3** (`check_writers.py`):
  - cả 24.000 ảnh (và 64.000 ảnh của bộ lớn) có mọi chữ số cùng một người viết, đúng bằng cột `writer`;
  - ảnh MNIST nguồn đúng chữ số của nhãn, không ảnh nguồn nào dùng hai lần trong cùng một ảnh;
  - không người viết nào xuất hiện ở hai tập;
  - 20.000 ảnh train đầu, validation và test của bộ lớn trùng từng pixel với v3.
- **Bộ đã khoá 60k / 10k / 10k:**
  - 60.000 ảnh train trùng từng byte với `v3_big`;
  - 2.000 ảnh validation và test đầu trùng từng byte với `v3`;
  - test 10.000 ảnh có đủ 297 người viết của MNIST-test.
- **v1, v2 chạy lại** (`check_writers.py`): nhãn và từng pixel của cả 48.000 ảnh trùng bản gốc (với Pillow 10.4); 0 ảnh có mọi chữ số cùng một người viết.
- **`data_utils` và `metrics`:**
  - Căn chỉnh cửa sổ đúng trên 200 mẫu ngẫu nhiên; mã hoá rồi giải mã lại nhãn đúng; phần đệm ảnh toàn số 0.
  - `metrics.nse` cho cùng kết quả với `sklearn.metrics.r2_score`, còn `metrics.r2` thì khác, đúng như mong đợi.

## Ghi nguồn

- MNIST: LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11).
- QMNIST (mã người viết): Yadav, C., Bottou, L. (2019). Cold case: the lost MNIST digits. *Advances in Neural Information Processing Systems 32*. https://github.com/facebookresearch/qmnist (giấy phép BSD).
- Bộ v2 sinh bằng `task3/generate_data_v2.py` với seed 2027 (train), 2028 (validation), 2029 (test).
- Bộ v3 sinh bằng `task3/generate_data_v3.py` với seed 2030 (chia người viết), 2031 (train), 2032 (validation), 2033 (test).
