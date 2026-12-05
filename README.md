# Traffic Volume Forecasting & License Plate Recognition

Đồ án cuối kỳ môn **Deep Learning — Nhóm 3**, thực hiện hai bài toán dự báo chuỗi và nhận dạng chuỗi ký tự bằng TensorFlow/Keras.

**Thành viên:** Nguyễn Phương Đông · Nguyễn Thị Thu Trang · Phạm Vân Thư.

| Nội dung | Notebook | Báo cáo |
|---|---|---|
| Task 2 — Dự báo lưu lượng giao thông | [traffic_forecasting.ipynb](task2_traffic_forecasting/traffic_forecasting.ipynb) | [Report PDF](report/main.pdf) |
| Task 3 — Nhận dạng biển số xe | [license_plate_recognition.ipynb](task3_plate_recognition/license_plate_recognition.ipynb) | Cùng báo cáo trên |

Phạm vi triển khai là **Task 2 và Task 3**. Giữ số thứ tự task để đối chiếu với đề bài.

## 1. Tổng quan

### Task 2 — Multi-Step Traffic Volume Forecasting

Sử dụng **24 giờ lịch sử của 5 biến** để dự báo lưu lượng giao thông trong **5 giờ tiếp theo**. Năm biến đầu vào gồm `traffic_volume`, `temp`, `rain_1h`, `snow_1h` và `clouds_all`.

```text
24 giờ lịch sử → LSTM Encoder → LSTM Decoder + Attention → 5 giá trị dự báo
```

- Input: `(N, 24, 5)`; output: `(N, 5, 1)`.
- Encoder và Decoder đều có 64 units; dùng dot-product Attention.
- Quy ước `t` là giờ cuối đã quan sát; target là `t+1` đến `t+5`.
- Đánh giá R², NSE, MAE và RMSE tổng thể và riêng từng horizon, sau khi đổi về thang đo gốc.

### Task 3 — License Plate Recognition

Nhận dạng chuỗi ký tự từ vùng biển số được xác định bằng annotation `xywhr`.

```text
Ảnh + annotation → Crop, xoay thẳng → CNN → BiLSTM
                  → LSTM Decoder + AdditiveAttention → Chuỗi biển số
```

- Ảnh sau xử lý: RGB, kích thước **192 × 64 pixel**, chuẩn hóa về `[0, 1]`.
- CNN gồm 4 block; BiLSTM có 64 units mỗi chiều; Decoder có 128 units.
- Vocabulary gồm 36 ký tự và 3 token `PAD`, `START`, `END`.
- Huấn luyện bằng teacher forcing và masked cross-entropy; dự đoán bằng greedy decoding.
- Học trọng số từ đầu, không dùng OCR pretrained. Vị trí biển số lấy từ annotation; project chưa triển khai detector.

## 2. Cấu trúc repository

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── download_traffic_dataset.py
│   └── download_license_plate_dataset.py
├── data/raw/                              # Dữ liệu tải về, không đưa lên Git
│   ├── task2/
│   │   └── Metro_Interstate_Traffic_Volume.csv
│   └── task3/data/
│       ├── train-*.parquet
│       ├── validation-*.parquet
│       └── test-*.parquet
├── task2_traffic_forecasting/
│   ├── traffic_forecasting.ipynb
│   ├── outputs/                          # CSV và biểu đồ
│   └── checkpoints/                      # Tạo sau training, chỉ lưu local
├── task3_plate_recognition/
│   ├── license_plate_recognition.ipynb
│   ├── outputs/                          # Prediction, metric và hình
│   └── checkpoints/                      # Chỉ lưu local
├── report/
│   └── main.pdf                          # Báo cáo hoàn chỉnh
├── PROJECT_GUIDELINES.md
├── REPORT_STRUCTURE.md
├── Code mẫu của cô/
└── PDF Lectures/
```

Mỗi task có **một notebook chính**, lưu kết quả trực tiếp vào `outputs/`. Dữ liệu gốc, môi trường `.venv` và checkpoints không có trong bản clone. Trong thư mục `report/`, chỉ bản PDF được đưa lên Git.

## 3. Cài đặt môi trường

Chạy các lệnh từ **thư mục gốc repository**. Môi trường được ghi nhận cho lần chạy Task 2 là Python **3.13.7** và TensorFlow **2.21.0**.

**macOS / Linux:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows PowerShell:**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Để chạy trong VS Code, cài hai extension **Python** và **Jupyter**, sau đó chọn kernel `.venv` cho notebook.

`requirements.txt` chưa khóa phiên bản. Phiên bản cài đặt và kết quả training có thể khác giữa các máy; seed của hai mô hình được đặt là `42`.

## 4. Chuẩn bị dữ liệu

### Task 2

Nguồn: [Metro Interstate Traffic Volume — UCI](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).

```bash
python -c "from pathlib import Path; Path('data/raw/task2').mkdir(parents=True, exist_ok=True)"
python src/download_traffic_dataset.py
```

File CSV sau giải nén nằm tại `data/raw/task2/Metro_Interstate_Traffic_Volume.csv`. Nếu đã có file ở đúng vị trí, bỏ qua bước tải.

Notebook tổng hợp các bản ghi cùng timestamp, xử lý giá trị thời tiết bất thường và chia dữ liệu theo thời gian với tỷ lệ **70% / 15% / 15%**. Median và scaler chỉ được fit trên train. Chỉ tạo windows có đủ 29 giờ liên tục, không vượt ranh giới giữa các tập.

### Task 3

Nguồn: [Taiwan License Plate Recognition — Hugging Face](https://huggingface.co/datasets/EZCon/taiwan-license-plate-recognition).

```bash
python src/download_license_plate_dataset.py
```

Script tải các shard Parquet về `data/raw/task3/data/`. Notebook giữ nguyên các split của nguồn, crop và xoay thẳng theo `xywhr`, đồng thời thống nhất dấu phân cách `·` thành `-`. Vocabulary chỉ được xây dựng từ nhãn train.

## 5. Chạy notebook

1. Mở notebook của task cần chạy và chọn kernel `.venv`.
2. Chọn **Restart Kernel**, sau đó **Run All**.
3. Chờ training và đánh giá hoàn tất, rồi lưu notebook để giữ output của lần chạy.

Kernel có thể chạy từ thư mục gốc repository hoặc thư mục của task tương ứng. Hai notebook tự xác định đường dẫn dữ liệu trong hai trường hợp này.

**Run All sẽ huấn luyện từ đầu.** Nếu chỉ muốn xem kết quả đã lưu, mở notebook hoặc đọc CSV trong `outputs/`. Chạy lại riêng cell `model.fit()` trên model đã train sẽ tiếp tục học từ trọng số hiện tại.

### Các file được tạo

| Task | Outputs | Checkpoints sau training |
|---|---|---|
| Task 2 | Bảng chia tập, khoảng thiếu giờ, lịch sử training, dự đoán test, metric và biểu đồ | `traffic_forecasting.keras`, `preprocessing.joblib` |
| Task 3 | Lịch sử training, dự đoán và metric validation/test, metric one-hot, learning curves và ví dụ đúng/sai | `best.weights.h5` |

Task 2 hiện có bảng metric và hình được xuất từ output của notebook chính. CSV dự đoán đầy đủ, lịch sử training và checkpoint sẽ được tạo khi chạy lại các cell tương ứng sau training. Với Task 3, notebook nạp lại checkpoint có validation loss thấp nhất trước khi đánh giá.

## 6. Kết quả đã lưu

### Task 2

Số windows train / validation / test: **16.665 / 5.723 / 5.761**.

| Phạm vi test | R² | NSE | MAE (xe/giờ) | RMSE (xe/giờ) |
|---|---:|---:|---:|---:|
| Overall | 0,9667 | 0,9667 | 229,84 | 360,83 |
| t+1 | 0,9833 | 0,9833 | 176,36 | 256,07 |
| t+5 | 0,9538 | 0,9538 | 263,16 | 425,74 |

Bảng đủ năm horizon: [test_metrics.csv](task2_traffic_forecasting/outputs/test_metrics.csv). Trọng số dùng để đánh giá được chọn theo validation loss thấp nhất tại **epoch 50** trong lần chạy đã lưu.

### Task 3

Số ảnh train / validation / test: **1.812 / 518 / 259**. Mô hình có **551.207 tham số**; checkpoint tốt nhất của lần chạy đã lưu ở **epoch 48** trong 50 epochs.

| Tập đánh giá | Đọc đúng toàn bộ biển | Plate accuracy | CER |
|---|---:|---:|---:|
| Validation | 479 / 518 | 92,47% | 2,01% |
| Test | 242 / 259 | 93,44% | 1,52% |

Xem [test_metrics.csv](task3_plate_recognition/outputs/test_metrics.csv) và [test_predictions.csv](task3_plate_recognition/outputs/test_predictions.csv).

Các metric bổ sung trên **one-hot căn theo vị trí**: R²/NSE **0,968713**, MAE **0,000823**, RMSE **0,028683**. MAE và RMSE này không có đơn vị ký tự; plate accuracy và CER đánh giá trực tiếp kết quả nhận dạng chuỗi.

### Giới hạn đánh giá

Kết quả phản ánh một lần chạy của mỗi mô hình, chưa có ablation để tách đóng góp của từng thành phần. Split nguồn Task 3 có ảnh trùng byte giữa các tập, gồm **6 ảnh test trùng với train**; test cũng đã được xem trong các thí nghiệm trước của project. Vì vậy, điểm số chưa chứng minh khả năng tổng quát hóa trên tập ảnh hoặc xe hoàn toàn độc lập. Chi tiết được trình bày trong report.

## 7. Báo cáo và tài liệu

- [Báo cáo PDF hoàn chỉnh](report/main.pdf): lý thuyết, phương pháp, kết quả, phân tích lỗi và hạn chế của hai task.
- [Đề bài gốc](Final%20Project%20Requirements%202026.pdf).
- [Dàn ý báo cáo](REPORT_STRUCTURE.md) và [phân công triển khai](PROJECT_GUIDELINES.md).

Số liệu trong README và report lấy từ các kết quả đã lưu. Khi train lại, dùng output của lần chạy mới để cập nhật bảng và nhận xét tương ứng.
