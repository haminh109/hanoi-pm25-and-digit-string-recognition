# Dự báo PM2.5 Hà Nội và đọc chuỗi chữ số viết tay

*Short-term PM2.5 forecasting for Hanoi and handwritten digit-string recognition with attention-based recurrent networks. Deep Learning final project.*

Đây là bài cuối kỳ môn Deep Learning, làm theo nhóm. Đề tài dùng hai bộ dữ liệu do nhóm tự xây dựng:

| Task | Bài toán | Dữ liệu |
|---|---|---|
| Task 1 | Dự báo nồng độ PM2.5 ở Hà Nội lúc 2 giờ tới (t + 2, mỗi bước 1 giờ) bằng mạng RNN có attention | Số liệu Open-Meteo theo giờ (chất lượng không khí CAMS Global, khí tượng ERA5), 08/2022–10/2026 |
| Task 2 | Dự báo PM2.5 cho 5 giờ liên tiếp (t + 1 … t + 5) bằng Encoder–Decoder có attention | Cùng bộ dữ liệu với Task 1 |
| Task 3 | Đọc chuỗi 3–8 chữ số viết tay trong ảnh, ví dụ ra `"20369"` | Ảnh ghép từ chữ số MNIST, mỗi chuỗi do một người viết; sinh bằng script của nhóm |

Repo gồm:
- Task 1–2: ba notebook `01`–`03` và kết quả trong `task1_2_outputs/`, dùng dữ liệu và các phát hiện trong `task1_2/`;
- `task1_2/`: phần Task 1–2 của Lam (dữ liệu, script tải, khám phá dữ liệu, các thí nghiệm ban đầu gồm cả Task 1 bước 3 giờ), lấy nguyên từ repo [Malnoad/pm25-hanoi-forecasting](https://github.com/Malnoad/pm25-hanoi-forecasting), commit `7874ba5`, 01/12/2026;
- toàn bộ phần Task 3 (notebook, script, kết quả) và gói dữ liệu Task 3 trong `FinalDeepData/`;
- proposal ban đầu của nhóm.

## Task 1: dự báo PM2.5 lúc 2 giờ tới

Ở mỗi giờ t, mô hình đọc 24 giờ gần nhất với 14 đầu vào (PM2.5, PM10, 6 biến khí tượng, 6 đặc trưng thời gian) và dự báo PM2.5 lúc t + 2. Ví dụ hiện tại là 10:00 thì dự báo cho 12:00, đúng như ví dụ của đề.
- **Cùng bộ dữ liệu với Task 2:** cùng file `task1_2/data/hanoi_1h.csv`, cùng đầu vào, cửa sổ và cách chia theo giờ Hà Nội: train 08/2022–12/2024, validation 01–06/2025, test 07–12/2025, kiểm tra thêm 01–10/2026.
- **Mô hình chính:** GRU + Attention (Bahdanau), cùng encoder với Task 2. Mạng học phần thay đổi của PM2.5 từ giờ t đến t + 2, và dự báo cuối là trung bình của 5 seed.

**Kết quả** (RMSE, MAE tính bằng µg/m³):

| Mô hình | NSE test | RMSE test | MAE test | NSE 01–10/2026 |
|---|---:|---:|---:|---:|
| Giữ nguyên giá trị hiện tại (persistence) | 0,765 | 15,56 | 10,02 | 0,755 |
| Hồi quy tuyến tính | 0,883 | 10,97 | 7,08 | 0,862 |
| GRU + Attention (5 seed) | 0,883 ± 0,009 | 10,98 | 7,10 | 0,874 ± 0,010 |
| GRU + Attention, học phần thay đổi (5 seed) | 0,897 ± 0,004 | 10,31 | 6,76 | 0,884 ± 0,003 |
| **Mô hình cuối: trung bình dự báo của 5 seed** | **0,902** | **10,05** | **6,57** | **0,889** |

- **So với hồi quy tuyến tính:** mô hình cuối hơn +0,019 NSE trên test (khoảng tin cậy 95%: +0,012 đến +0,025) và +0,027 trên 2026.
- **So với Task 2:** ngang bước t + 2 của mô hình Task 2 (0,902 so với 0,905; chênh lệch không có ý nghĩa thống kê).
- **Thí nghiệm:**
  - E1 so sánh RNN, LSTM, GRU, GRU + Attention và bản học phần thay đổi. GRU ổn định hơn LSTM. Attention một mình làm dự báo lệch mức; học phần thay đổi sửa được lỗi này.
  - E2 thử cửa sổ 12, 24 và 48 giờ; E3 thử bộ 14, 45 và 7 đầu vào. Cả hai không đổi kết luận.

Notebook: `02_task1_model.ipynb`. Bản Task 1 bước 3 giờ của Lam (dự báo 6 giờ tới, NSE 0,524) vẫn nằm trong `task1_2/02_task1.ipynb` như một phần mở rộng.

## Task 2: dự báo PM2.5 cho 5 giờ liên tiếp

Với cùng đầu vào như Task 1, mô hình dự báo PM2.5 lúc t + 1, …, t + 5. Đề viết "the next five consecutive time steps, starting from the current time step". Giá trị lúc t đã nằm trong đầu vào và là đầu vào đầu tiên của decoder, nên 5 bước cần dự báo là t + 1 … t + 5, giống cách code mẫu của môn đặt nhãn.
- **Ba mô hình theo bài giảng:**
  - Encoder–Decoder kiểu RepeatVector như code mẫu của môn;
  - Seq2Seq có decoder nhận PM2.5 của bước trước (chương 8);
  - Seq2Seq + Attention Bahdanau, là mô hình chính.

  Mô hình học bằng teacher forcing và dự báo theo kiểu greedy.
- **Biến bị loại:** CO, NO2, SO2 và bụi, vì Open-Meteo nội suy các biến này từ số 3 giờ bằng giá trị của những giờ sau. 60 giờ CAMS lỗi tháng 12/2022 được đánh dấu là thiếu.

**Kết quả gộp 5 bước** (5 seed; RMSE tính bằng µg/m³):

| Mô hình | NSE test | RMSE test | NSE 01–10/2026 |
|---|---:|---:|---:|
| Giữ nguyên giá trị hiện tại (persistence) | 0,553 | 21,49 | 0,541 |
| Hồi quy tuyến tính (mỗi bước một mô hình) | 0,792 | 14,64 | 0,757 |
| Encoder–Decoder RepeatVector (code mẫu) | 0,780 ± 0,013 | 15,08 | 0,769 ± 0,006 |
| Seq2Seq GRU | 0,806 ± 0,021 | 14,12 | 0,790 ± 0,010 |
| Seq2Seq GRU + Attention | 0,806 ± 0,006 | 14,14 | 0,799 ± 0,005 |
| **Mô hình cuối: trung bình dự báo của 5 seed** | **0,816** | **13,79** | **0,810** |

- **So với hồi quy tuyến tính:** mô hình cuối hơn ở cả 5 bước, có ý nghĩa thống kê. Gộp 5 bước, mô hình hơn +0,023 NSE trên test (khoảng tin cậy 95%: +0,013 đến +0,034). Theo từng bước, NSE giảm từ 0,967 ở t + 1 xuống 0,646 ở t + 5.
- **Vai trò của attention:** attention không làm điểm trung bình cao hơn, nhưng làm mô hình ổn định hơn nhiều giữa các seed.
- **Không giúp thêm:** scheduled sampling (E5) và bộ 45 đầu vào.

Notebook: `03_task2_model.ipynb`.

**Hai lưu ý về dữ liệu, ảnh hưởng cả Task 1 và Task 2** (chi tiết trong `01_task1_2_data.ipynb` và `task1_2/DATA_DICTIONARY.md`):
- **CAMS đổi phiên bản mô hình ngày 12/11/2024** (chu kỳ 49r1). Tỉ lệ PM2.5/PM10 nhảy từ khoảng 0,69 lên gần 1,0. Vì vậy gần như toàn bộ train thuộc phiên bản cũ, còn validation và test thuộc phiên bản mới.
- **Số liệu là số của mô hình CAMS** (ô lưới khoảng 45 km), không phải số đo tại trạm.

## Task 3: mô hình CNN + BiLSTM + LSTM decoder + Attention

![Sơ đồ kiến trúc mô hình Task 3](task3_outputs/figures/model_architecture.png)

Mô hình hoạt động qua ba bước:
1. CNN kiểu VGG biến ảnh 32 × 256 thành một dãy 64 cột, xếp từ trái sang phải.
2. BiLSTM đọc dãy cột này theo cả hai chiều.
3. LSTM decoder sinh lần lượt từng chữ số, dừng ở `<eos>`. Ở mỗi bước, attention cộng (Bahdanau) chỉ cho decoder biết cần nhìn vào cột nào.

Trong hình, các đường xanh là trọng số attention thật của mô hình khi đọc ảnh ví dụ.

**Kết quả trên 2.000 ảnh test v3** (mỗi chuỗi do một người viết; người viết của tập test không có trong tập train):

| Mô hình | Số tham số | Đọc đúng cả chuỗi | CER |
|---|---:|---:|---:|
| CNN + nhiều đầu softmax (mốc so sánh) | 9.709.429 | 76,75% | 6,05% |
| CNN + LSTM decoder + Attention (bỏ BiLSTM) | 2.056.013 | 79,50% | 8,03% |
| CNN + BiLSTM + LSTM decoder (bỏ attention) | 2.252.877 | 93,30% | 1,59% |
| **CNN + BiLSTM + LSTM decoder + Attention** | 2.318.669 | **94,10%** | **1,18%** |
| Mô hình trên, gộp 3 seed (ensemble) | 3 × 2.318.669 | 95,35% | 0,89% |
| Mô hình trên, huấn luyện với 60.000 ảnh thay vì 20.000 | 2.318.669 | **96,65%** | **0,63%** |

- **Độ tin cậy:** khoảng tin cậy 95% (bootstrap) của mô hình chính là 92,95–95,05%; chạy với ba seed được 94,35 ± 0,22%.
- **Quy đổi chuỗi ra số, theo từng chữ số:** R² = 0,970, NSE = 0,969, MAE = 0,053, RMSE = 0,504.
- **Ghép một người viết (v3) hay nhiều người viết (v2):** trên test v3, mô hình học trên v3 đếm đúng số chữ số hơn mô hình học trên v2 (8 so với 25 ảnh sai độ dài).
- **Beam search** (k = 3 và 5) chỉ sửa được 3/2.000 ảnh. **Tăng cường dữ liệu mạnh hơn** giảm học vẹt rõ nhưng chỉ tăng 0,95 điểm, chưa chắc chắn theo bootstrap.
- **Đọc kèm độ tự tin:** chuyển 10% ảnh kém tự tin nhất cho người kiểm tra thì độ chính xác trên phần còn lại là 98,1%.

Notebook `05_task3_model.ipynb` có thêm phân tích lỗi và bản đồ attention. Các bảng kết quả đầy đủ nằm trong `task3_outputs/results/`.

## Cấu trúc thư mục

```
.
├── 01_task1_2_data.ipynb        Task 1–2: dữ liệu dùng chung, cách chia, chu kỳ ngày, đoạn lỗi 12/2022, bước gãy CAMS
├── 02_task1_model.ipynb         Task 1: mô hình mốc, 5 mô hình RNN, thí nghiệm E1–E3, mô hình cuối, attention, phân tích lỗi
├── 03_task2_model.ipynb         Task 2: 3 mô hình Encoder–Decoder, thí nghiệm E4–E5, chọn đầu vào, mô hình cuối, attention
├── task1_model.py               Task 1: các mô hình RNN dạng script (huấn luyện + đánh giá), thêm GRU học phần thay đổi không attention
├── task2_model.py               Task 2: 3 mô hình Encoder–Decoder dạng script (huấn luyện + đánh giá theo từng bước)
├── task1_2_outputs/
│   ├── figures/, results/       hình và bảng kết quả Task 1–2 (CSV, JSON)
│   └── models/                  lịch sử huấn luyện từng epoch; trọng số không đăng kèm
├── task1_2/                     Task 1–2 bản của Lam: dữ liệu, EDA, thí nghiệm ban đầu (giữ nguyên cấu trúc)
│   ├── eda.ipynb                khám phá dữ liệu
│   ├── 02_task1.ipynb           Task 1: mô hình mốc, 6 biến thể RNN, attention, thí nghiệm E1–E3
│   ├── 03_task2.ipynb           Task 2: Seq2Seq có attention, chọn bộ đầu vào, thí nghiệm E4
│   ├── data/                    hanoi_3h.csv, hanoi_1h.csv, meta.json (đường dẫn tải, ô lưới, ngày tải)
│   ├── download_data.py         tải lại số liệu từ Open-Meteo
│   ├── data.py, baselines.py, models_task1.py, models_task2.py, train.py, metrics.py
│   ├── exp_task1.py, exp_task2.py   chạy thí nghiệm, ghi kết quả vào results/ (không đăng kèm)
│   ├── test_data.py, test_metrics.py   kiểm tra dữ liệu và cách tính chỉ số
│   ├── figures/, report/, tools/, reference/
│   ├── DATA_DICTIONARY.md, FEATURE_RULES.md, PLAN.md
│   └── requirements.txt
├── 04_task3_data.ipynb          Task 3: khám phá dữ liệu, kiểm tra cùng người viết, đệm ảnh, mã hoá nhãn, tăng cường dữ liệu
├── 05_task3_model.ipynb         Task 3: mô hình, huấn luyện, greedy/beam search, đánh giá, thí nghiệm so sánh, khoảng tin cậy
├── task3_model.py               Task 3: riêng mô hình chính dạng script (huấn luyện + đánh giá trên tập test)
├── task3_outputs/
│   ├── figures/                 hình dùng cho báo cáo
│   ├── results/                 bảng kết quả (CSV) và task3_summary.json
│   └── models/                  lịch sử huấn luyện từng epoch (*_history.json); trọng số không đăng kèm
├── FinalDeepData/               gói dữ liệu Task 3 và code dùng chung, xem FinalDeepData/README.md
│   ├── common/                  data_utils.py (đọc dữ liệu), metrics.py (R², NSE, MAE, RMSE, chỉ số Task 3)
│   └── task3/                   script sinh ảnh (generate_data_v3.py), kiểm tra người viết (check_writers.py), file khoá bộ dữ liệu
└── Proposal_PM2.5_Ha_Noi_va_chuoi_so_viet_tay.pdf   proposal ban đầu (bước 3 giờ)
```

## Dữ liệu

- **Task 1–2:** số liệu nằm sẵn trong `task1_2/data/`, từ 04/08/2022 đến 31/10/2026 (giờ UTC).
  - `hanoi_1h.csv`: 37.200 giờ, 50 cột, dùng cho cả Task 1 và Task 2.
  - `hanoi_3h.csv`: 12.400 mốc 3 giờ, dùng cho bản Task 1 bước 3 giờ của Lam.

  `task1_2/DATA_DICTIONARY.md` mô tả từng biến, đơn vị và các lưu ý. Tải lại bằng `python download_data.py` trong thư mục `task1_2/`.
- **Task 3:** bộ ảnh không có trong repo. Sinh lại bộ chính v3 bằng một lệnh, khoảng 20 giây:

  ```bash
  cd FinalDeepData/task3
  python generate_data_v3.py     # tự tải MNIST (11 MB) và nhãn mở rộng của QMNIST (1 MB), sinh 20.000 / 2.000 / 2.000 ảnh
  cd ../..
  ```

  - **Mỗi ảnh là chữ của một người viết.** MNIST không kèm mã người viết. Script lấy mã người viết của từng ảnh MNIST từ QMNIST (Yadav & Bottou, 2019), rồi chỉ ghép chữ số của cùng một người vào một chuỗi. Train, validation và test dùng ba nhóm người viết khác nhau.
  - **Hai bản cũ v1, v2:** mỗi chữ số lấy từ một ảnh MNIST bất kỳ (trung bình 5,5 người viết mỗi ảnh); `check_writers.py` kiểm tra điều này.
    - v2 chỉ còn dùng ở mục 11 của notebook 05 để so sánh; thiếu v2 thì notebook bỏ qua mục này.
    - Sinh v2 bằng `python generate_data.py && python generate_data_v2.py`, vì v2 dùng cách chia ảnh MNIST của v1.
  - **Tái lập được:** seed được cố định, nên nhãn, người viết và ảnh MNIST nguồn luôn giống hệt bộ nhóm đã dùng. Ảnh giống hệt từng pixel khi dùng cùng phiên bản Pillow (nhóm dùng Pillow 13, NumPy 2.5); phiên bản khác có thể lệch vài mức xám.
  - **Bộ 60.000 ảnh train** (`mnist_sequences_v3_big`) được notebook và `task3_model.py --data v3_big` tự sinh khi cần.
  - **Bộ đã khoá 60.000 / 10.000 / 10.000 ảnh** (`mnist_sequences_v3_60k_10k_10k`) được `task3_model.py` tự sinh khi cần. 60.000 ảnh train đầu trùng `v3_big`; 2.000 ảnh validation và test đầu trùng `v3`.

## Chạy code Task 1–2

- **Notebook:** mở `01_task1_2_data.ipynb`, `03_task2_model.ipynb`, rồi `02_task1_model.ipynb` từ thư mục gốc của repo. Cả ba đã chạy sẵn, nên mở ra là thấy kết quả.
  - Cần Keras 3 (TensorFlow hoặc PyTorch), numpy, pandas, scikit-learn, matplotlib.
  - Trọng số không đăng lên GitHub. Khi chưa có trọng số, notebook tự huấn luyện: khoảng 1 giờ cho Task 2 và 45 phút cho Task 1 trên CPU.
  - Đặt `RETRAIN = True` để huấn luyện lại.
- **Bản của Lam** trong `task1_2/`:

  ```bash
  cd task1_2
  pip install -r requirements.txt
  python test_data.py && python test_metrics.py   # kiểm tra dữ liệu và cách tính chỉ số
  ```

  Các notebook `eda.ipynb`, `02_task1.ipynb` và `03_task2.ipynb` đã chạy sẵn. Chạy lại thí nghiệm bằng `exp_task1.py` và `exp_task2.py`; cách dùng ghi ở đầu mỗi file.

## Chạy code Task 3

Cần Python 3.10 trở lên:

```bash
pip install "keras>=3" tensorflow numpy pandas pillow matplotlib h5py
```

Code viết bằng Keras 3, nên cũng chạy được với PyTorch: cài `torch` rồi đặt `KERAS_BACKEND=torch`.

- **Notebook:** mở từ thư mục gốc của repo, sau khi đã sinh dữ liệu.
  - Repo không kèm trọng số, nên `05_task3_model.ipynb` huấn luyện 9 mô hình (8 mô hình trên v3 và mô hình so sánh trên v2), mất khoảng 4,5 giờ trên GPU Apple M4 Pro.
  - Đặt `RUN_EXPERIMENTS = False` để chỉ huấn luyện mô hình chính, khoảng 25 phút.
- **Script** (kết quả lưu vào `checkpoints/`):

  ```bash
  python task3_model.py                        # bộ đã khoá: 60.000 / 10.000 / 10.000 ảnh v3, seed 42
  python task3_model.py --data v3              # bộ 20.000 / 2.000 / 2.000 ảnh của notebook 05
  python task3_model.py --data v3_60k_10k_10k --train-size 20000   # N ảnh train đầu của bộ lớn
  ```

  - **Bộ dữ liệu đã khoá.** Mặc định script chỉ train trên bộ ghi trong `FinalDeepData/task3/task3_dataset_lock.json`. Trước khi train, script kiểm tra mã SHA-256 của ảnh và nhãn; bộ khác dù một pixel thì dừng.
  - **Vì sao chọn 60.000 / 10.000 / 10.000.** Validation và test cố định 10.000 ảnh mỗi tập. Chỉ đổi lượng train (10k, 20k, 40k, 60k) và chọn theo validation; test chỉ để báo cáo. Đường học nằm trong file khoá:

    | Ảnh train | Validation | Test |
    |---|---|---|
    | 10.000 | 91,76% | 93,16% |
    | 20.000 | 93,08% | 94,42% |
    | 40.000 | 94,43% | 95,50% |
    | **60.000** | **94,72%** | 95,25% |

    Mỗi lượng train chạy một seed; 40k và 60k chênh nhau trong mức dao động giữa các seed.

- **Google Colab:**
  1. Mở notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haminh109/hanoi-pm25-and-digit-string-recognition/blob/main/05_task3_model.ipynb)
  2. Chọn *Runtime → Change runtime type → GPU*.
  3. Thêm một ô ở đầu notebook rồi chạy lần lượt:

  ```python
  !git clone -q https://github.com/haminh109/hanoi-pm25-and-digit-string-recognition.git
  %cd hanoi-pm25-and-digit-string-recognition
  !cd FinalDeepData/task3 && python generate_data_v3.py && python generate_data.py && python generate_data_v2.py
  ```

- **Máy Mac dùng Anaconda:** nếu `import tensorflow` bị treo (lỗi `mutex.cc ... Lock blocking`, do xung đột với `pyarrow`), dùng một môi trường mới không có `pyarrow`, hoặc chạy trên Colab.

## Ghi nguồn dữ liệu

- Số liệu Task 1–2: [Open-Meteo](https://open-meteo.com/), gồm Historical Weather API (ERA5) và Air Quality API (CAMS Global, Copernicus Atmosphere Monitoring Service). Dữ liệu dùng theo giấy phép CC BY 4.0.
- MNIST: LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11).
- Mã người viết của ảnh MNIST: QMNIST, Yadav, C., Bottou, L. (2019). Cold case: the lost MNIST digits. *Advances in Neural Information Processing Systems 32*. https://github.com/facebookresearch/qmnist (giấy phép BSD).
