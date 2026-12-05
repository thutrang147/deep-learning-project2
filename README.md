# Multi-Step Traffic Volume Forecasting and License Plate Recognition Using Deep Learning

Project cuối kỳ Deep Learning — Nhóm 3: **Đông, Trang, Thư**.

Theo kế hoạch cập nhật của nhóm, chỉ thực hiện **Task 2 và Task 3**. Giữ nguyên số task để đối chiếu yêu cầu của cô; Task 1 đã được bỏ khỏi cấu trúc làm việc. Các file đề bài và mẫu báo cáo gốc được giữ nguyên để tham khảo.

## Hai bài toán

- **Task 2 — Trang phụ trách chính:** dùng 24 giờ lịch sử gồm 5 biến quan sát (lưu lượng, nhiệt độ, mưa, tuyết và mây) để dự báo `traffic_volume` trong 5 giờ tiếp theo bằng LSTM Encoder–Decoder + Attention. Đánh giá R², NSE, MAE, RMSE tổng thể và từng bước.
- **Task 3 — Đông phụ trách chính:** cắt ảnh biển số theo `xywhr`, dùng CNN–BiLSTM Encoder, additive Attention và LSTM Decoder để sinh chuỗi `license_number`. Thư phụ trách đánh giá; Trang kiểm tra dự đoán và giải mã ID thành chuỗi.

Task 2 sử dụng **TensorFlow/Keras**, theo kiến trúc Encoder–Decoder trong code mẫu của cô.

## Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt                     # Thư viện Python
├── src/
│   ├── download_traffic_dataset.py       # Tải và giải nén dữ liệu Task 2
│   └── download_license_plate_dataset.py # Tải Parquet gốc Task 3 từ Hugging Face
├── PROJECT_GUIDELINES.md                  # Phân công và quy tắc triển khai
├── REPORT_STRUCTURE.md                    # Dàn ý báo cáo cho hai task
├── Final Project Requirements 2026.pdf    # Đề bài gốc
├── Final Major Assignment Report 2026.docx # Mẫu báo cáo gốc
├── Code mẫu của cô/                       # Code tham khảo, giữ nguyên
├── PDF Lectures/                          # Bài giảng, giữ nguyên
├── data/raw/
│   ├── task2/                            # CSV giao thông, không đưa lên Git
│   └── task3/                            # Dữ liệu ảnh, không đưa lên Git
├── task2_traffic_forecasting/
│   ├── traffic_forecasting.ipynb          # Notebook chính của Trang
│   └── outputs/                          # Bảng dự báo, metric, biểu đồ
├── task3_plate_recognition/
│   ├── license_plate_recognition_baseline.ipynb # Baseline tham khảo
│   ├── license_plate_recognition_final.ipynb    # Notebook chính để nộp
│   └── outputs/                          # Metrics, predictions, lịch sử và hình
```

## Dữ liệu và trạng thái hiện tại

- Task 2: [Metro Interstate Traffic Volume — UCI](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume). Đặt CSV đã giải nén tại `data/raw/task2/Metro_Interstate_Traffic_Volume.csv`.
- Task 3: [Taiwan License Plate Recognition — Hugging Face](https://huggingface.co/datasets/EZCon/taiwan-license-plate-recognition). Giữ nguyên các split train/validation/test và ảnh gốc trong Parquet tại `data/raw/task3/data/`; annotation `xywhr` dùng để crop biển số.

Task 2 được triển khai trong [traffic_forecasting.ipynb](task2_traffic_forecasting/traffic_forecasting.ipynb), gồm preprocessing, LSTM Encoder–Decoder + Attention, training và evaluation. Task 3 được triển khai trong [notebook final](task3_plate_recognition/license_plate_recognition_final.ipynb); [notebook baseline](task3_plate_recognition/license_plate_recognition_baseline.ipynb) được giữ để tham khảo.

Các artifact của lượt chạy Task 2 được lưu trong `task2_traffic_forecasting/outputs/`; artifact Task 3 nằm trong `task3_plate_recognition/outputs/`. Metadata Task 3 ghi tên model `checkpoints/license_plate_model.keras`, nhưng file này không có trong repository. Notebook final không có lệnh xuất CSV/hình hoặc lưu model; chạy lại chỉ cập nhật output trong notebook và không tự làm mới các artifact đã commit. EarlyStopping khôi phục weights tốt nhất trong bộ nhớ sau training.

## Cài đặt môi trường và dữ liệu

### Tạo môi trường và cài thư viện

Mở terminal tại **thư mục gốc repository** (thư mục chứa README này). Môi trường đã dùng để chạy Task 2 là **Python 3.13.7 và TensorFlow 2.21.0**. Trên macOS/Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Trên Windows, tạo môi trường bằng `py -3.13 -m venv .venv` và kích hoạt trong PowerShell bằng `.venv\Scripts\Activate.ps1`, sau đó chạy hai lệnh pip ở trên.

Kiểm tra Python và TensorFlow trong môi trường đã kích hoạt:

```bash
python --version
python -c "import tensorflow as tf; print(tf.__version__)"
```

`requirements.txt` hiện không cố định phiên bản thư viện; phiên bản cài đặt và kết quả training có thể khác giữa các máy.

### Tải dataset Task 2

Chạy từ thư mục gốc repository. Tạo thư mục đích trước vì script tải dữ liệu hiện chưa tự tạo thư mục:

```bash
python -c "from pathlib import Path; Path('data/raw/task2').mkdir(parents=True, exist_ok=True)"
python src/download_traffic_dataset.py
```

Script tải gói ZIP từ UCI, đọc file GZIP bên trong và giải nén thành:

```text
data/raw/task2/Metro_Interstate_Traffic_Volume.csv
```

Nếu đã có CSV tại đúng vị trí này thì bỏ qua bước tải. Dữ liệu gốc được bỏ qua bởi `.gitignore`, nên không có sẵn trong repository sau khi clone.

### Tải dataset Task 3

Chạy từ thư mục gốc repository sau khi cài các thư viện trong `requirements.txt`:

```bash
python src/download_license_plate_dataset.py
```

Script tải các file Parquet gốc và `README.md` của dataset vào `data/raw/task3/`. Các ảnh chưa crop; notebook dùng ảnh gốc cùng annotation `xywhr` để tạo ảnh biển số đầu vào. Dữ liệu bị `.gitignore` bỏ qua, nên cần tải lại sau khi clone repository.

## Chạy notebook Task 2

1. Cài extension **Python** và **Jupyter** của Microsoft trong VS Code.
2. Mở [task2_traffic_forecasting/traffic_forecasting.ipynb](task2_traffic_forecasting/traffic_forecasting.ipynb).
3. Chọn **Select Kernel → Python Environments → `.venv`** vừa tạo.
4. Chọn **Restart Kernel**, sau đó **Run All** để chạy các cell theo thứ tự từ đầu đến cuối.
5. Chờ training và evaluation hoàn tất, rồi lưu notebook để giữ các bảng và biểu đồ trong output.

Notebook tự nhận diện thư mục gốc khi kernel chạy từ thư mục repository hoặc `task2_traffic_forecasting/`. Nếu gặp `FileNotFoundError`, kiểm tra thư mục làm việc trong một cell:

```python
from pathlib import Path
print(Path.cwd())
```

Nếu kernel đang chạy từ một thư mục khác, mở notebook từ thư mục repository hoặc `task2_traffic_forecasting/` rồi chạy lại.

## Kết quả Task 2

Notebook thực hiện tuần tự:

- Dùng 5 biến quan sát; xử lý giá trị thời tiết bất thường và tổng hợp các dòng cùng timestamp.
- Kiểm tra missing timestamps; chia train/validation/test theo thời gian với tỷ lệ 70%/15%/15%.
- Điền missing values và fit scaler chỉ trên train; tạo windows gồm 24 giờ input và 5 giờ target liên tục.
- Xây LSTM Encoder–Decoder với 64 units mỗi khối, kết hợp Attention; training tối đa 50 epochs với batch size 32.
- Tính R², NSE, MAE, RMSE overall và từng horizon trên test sau inverse transform.
- Vẽ learning curves, actual/predicted tại t+1 và một ví dụ dự báo đủ 5 giờ.

Model dùng đúng 5 feature đầu vào: `traffic_volume`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`. Số sample train/validation/test lần lượt là **16.665 / 5.723 / 5.761**. Input có shape `(samples, 24, 5)`, target có shape `(samples, 5, 1)`.

Lần chạy lại notebook 5 feature đạt overall **R²/NSE = 0,9667**, **MAE = 229,84 xe/giờ**, **RMSE = 360,83 xe/giờ**. Mô hình có **51.073 tham số**, chọn weights tại **epoch 50/50** theo validation loss thấp nhất.

Bảng [test_metrics.csv](task2_traffic_forecasting/outputs/test_metrics.csv), [test_predictions.csv](task2_traffic_forecasting/outputs/test_predictions.csv), [training_history.csv](task2_traffic_forecasting/outputs/training_history.csv), metadata `run_info.json` và các biểu đồ trong `task2_traffic_forecasting/outputs/` được tạo từ cùng lần chạy lại. Có 28.805 dòng dự đoán, tương ứng 5.761 sample × 5 horizon.

Notebook lưu kết quả trực tiếp vào `outputs/`. Model đã train và preprocessing được lưu tại `task2_traffic_forecasting/checkpoints/traffic_forecasting.keras` và `preprocessing.joblib`. Checkpoints chỉ giữ local theo `.gitignore`; sau khi clone, cần chạy notebook để tạo lại. Code notebook được giữ nguyên; chỉ output và các đoạn nhận xét được cập nhật theo lần chạy mới.

## Chạy notebook Task 3

Mở `task3_plate_recognition/license_plate_recognition_final.ipynb`, chọn kernel `.venv` rồi chạy các cell theo thứ tự. **Thư mục làm việc của kernel phải là `task3_plate_recognition/`** vì cell đọc dữ liệu dùng đường dẫn `../data/raw/task3/data`.

Có thể kiểm tra bằng một cell tạm hoặc Jupyter Console:

```python
from pathlib import Path
print(Path.cwd())
```

Nếu kernel đang ở thư mục gốc project, đổi thư mục làm việc của phiên chạy sang `task3_plate_recognition/` trước khi chạy notebook. Không cần thay đổi code notebook. Run All sẽ huấn luyện lại; để xem lượt chạy đã lưu, mở notebook và các CSV trong `outputs/`.

## Kết quả Task 3

Lượt chạy final đạt validation **482/518 (93,05%, CER 1,96%)** và test **239/259 (92,28%, CER 1,93%)**; epoch tốt nhất là **47/50**. Bốn metric bổ sung trên one-hot sequence đã căn chỉnh là R²/NSE **0,959306**, MAE **0,001070**, RMSE **0,032712**; đây là metric phụ trợ, không thay thế plate accuracy và CER. Chi tiết nằm trong `task3_plate_recognition/outputs/`, gồm `metrics.csv`, `one_hot_metrics.csv`, `validation_predictions.csv`, `test_predictions.csv`, `training_history.csv`, `vocabulary.json` và `run_info.json`. Số liệu này được đối chiếu với output đã lưu của notebook final.

Ảnh Figure 8 dùng cho báo cáo là `task3_plate_recognition/outputs/figure8_task3_test_examples.png`. Baseline là một cấu hình tham khảo có preprocessing và kiến trúc khác, không phải ablation tách riêng đóng góp của từng kỹ thuật.

Dataset giữ split của nguồn và có ảnh trùng byte giữa các tập, trong đó 6 ảnh test trùng với train; test cũng đã được xem trong các thí nghiệm trước. Kết quả cần được diễn giải trong phạm vi này.

## Báo cáo

Bản báo cáo local dùng Task 2 với 5 feature và Task 3 final. PDF hoàn chỉnh: `Group3_Project2_Report.pdf`; bản Word chỉnh sửa được: `report/Group3_Project2_Report.docx`. Các file report được `.gitignore` giữ riêng trên máy và không có trong bản clone.

Xem [quy chuẩn triển khai](PROJECT_GUIDELINES.md) và [dàn ý báo cáo](REPORT_STRUCTURE.md).
