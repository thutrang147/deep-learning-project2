# Multi-Step Traffic Volume Forecasting and License Plate Recognition Using Deep Learning

Project cuối kỳ Deep Learning — Nhóm 3: **Đông, Trang, Thư**.

Theo kế hoạch cập nhật của nhóm, chỉ thực hiện **Task 2 và Task 3**. Giữ nguyên số task để đối chiếu yêu cầu của cô; Task 1 đã được bỏ khỏi cấu trúc làm việc. Các file đề bài và mẫu báo cáo gốc được giữ nguyên để tham khảo.

## Hai bài toán

- **Task 2 — Trang phụ trách chính:** dùng 24 giờ lịch sử của 5 feature (lưu lượng, nhiệt độ, mưa, tuyết và mây) để dự báo `traffic_volume` trong 5 giờ tiếp theo bằng LSTM Encoder–Decoder + Attention. Đánh giá R², NSE, MAE, RMSE tổng thể và từng bước.
- **Task 3 — Đông phụ trách chính:** cắt ảnh biển số theo `xywhr`, dùng CNN Encoder + RNN/LSTM Decoder để sinh chuỗi `license_number`. Thư phụ trách đánh giá; Trang kiểm tra dự đoán và giải mã ID thành chuỗi.

Task 2 sử dụng **TensorFlow/Keras**, theo kiến trúc Encoder–Decoder trong code mẫu của cô.

## Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt                     # Thư viện Python
├── src/
│   ├── download_traffic_dataset.py       # Tải và giải nén dữ liệu Task 2
│   └── download_license_plate_dataset.py # Script Task 3 (chưa triển khai)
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
│   ├── checkpoints/                      # Model và preprocessing sau training
│   └── outputs/                          # Bảng dự báo, metric, biểu đồ
├── task3_plate_recognition/
│   ├── license_plate_recognition.ipynb    # Notebook chính của Đông
│   ├── checkpoints/                      # best.weights.h5 của notebook chính
│   └── outputs/                          # Bảng chuỗi thật/dự đoán, ảnh minh họa
└── report/
    └── figures/                          # Hình đã chọn để đưa vào báo cáo
```

## Dữ liệu và trạng thái hiện tại

- Task 2: [Metro Interstate Traffic Volume — UCI](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume). Đặt CSV đã giải nén tại `data/raw/task2/Metro_Interstate_Traffic_Volume.csv`.
- Task 3: [Taiwan License Plate Recognition — Hugging Face](https://huggingface.co/datasets/EZCon/taiwan-license-plate-recognition). Giữ các tập train/validation/test của nguồn; dữ liệu cục bộ đặt trong `data/raw/task3/`.

Task 2 được triển khai trong [traffic_forecasting.ipynb](task2_traffic_forecasting/traffic_forecasting.ipynb), gồm preprocessing, LSTM Encoder–Decoder + Attention, training và evaluation. Kết quả được hiển thị trong các cell output của notebook. Task 3 được triển khai riêng trong notebook biển số.

## Hướng dẫn chạy Task 2

### 1. Tạo môi trường và cài thư viện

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

### 2. Tải dataset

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

### 3. Mở và chạy notebook trong VS Code

1. Cài extension **Python** và **Jupyter** của Microsoft trong VS Code.
2. Mở [task2_traffic_forecasting/traffic_forecasting.ipynb](task2_traffic_forecasting/traffic_forecasting.ipynb).
3. Chọn **Select Kernel → Python Environments → `.venv`** vừa tạo.
4. Chọn **Restart Kernel**, sau đó **Run All** để chạy các cell theo thứ tự từ đầu đến cuối.
5. Chờ training và evaluation hoàn tất, rồi lưu notebook để giữ các bảng và biểu đồ trong output.

Notebook tự xác định đường dẫn dữ liệu khi kernel chạy từ thư mục gốc repository hoặc từ `task2_traffic_forecasting/`. Nếu gặp `FileNotFoundError`, kiểm tra file CSV và thư mục làm việc trong một cell:

```python
from pathlib import Path
print(Path.cwd())
```

Không cần đổi đường dẫn giữa hai thư mục chạy trên.

### 4. Nội dung và kết quả

Notebook thực hiện tuần tự:

- Chọn 5 feature numeric; xử lý giá trị thời tiết bất thường và tổng hợp các dòng cùng timestamp.
- Kiểm tra missing timestamps; chia train/validation/test theo thời gian với tỷ lệ 70%/15%/15%.
- Điền missing values và fit scaler chỉ trên train; tạo windows gồm 24 giờ input và 5 giờ target liên tục.
- Xây LSTM Encoder–Decoder với 64 units mỗi khối, kết hợp Attention; training tối đa 50 epochs với batch size 32.
- Tính R², NSE, MAE, RMSE overall và từng horizon trên test sau inverse transform.
- Vẽ learning curves, actual/predicted tại t+1 và một ví dụ dự báo đủ 5 giờ.

Với dữ liệu hiện tại, số sample train/validation/test lần lượt là **16.665 / 5.723 / 5.761**. Input có shape `(samples, 24, 5)`, target có shape `(samples, 5, 1)`.

Kết quả đã lưu trong notebook: overall **R²/NSE = 0,9667**, **MAE = 229,84 xe**, **RMSE = 360,83 xe**. Khi chạy lại, dùng kết quả của lần chạy mới để đối chiếu số liệu trong báo cáo.

Notebook hiển thị bảng và hình trực tiếp, đồng thời lưu CSV và biểu đồ thẳng vào `task2_traffic_forecasting/outputs/`. Sau training, model và preprocessing được lưu vào `task2_traffic_forecasting/checkpoints/`. Không cần checkpoint để chạy từ đầu. Nếu chỉ xem kết quả đã lưu thì mở notebook, không cần training lại; gọi lại cell `model.fit()` trên model đã train sẽ tiếp tục học từ weights hiện tại.

Outputs cũ của cấu hình 9 feature đã được bỏ. Các hình và bảng metric hiện tại được xuất từ kết quả đã lưu trong notebook chính dùng 5 feature; bảng metric giữ độ chính xác đã hiển thị trong notebook. `training_history.csv`, `test_predictions.csv` đầy đủ và checkpoint của Task 2 sẽ được tạo khi chạy lại các cell tương ứng, sau khi training.

## Hướng dẫn chạy Task 3

Mở [license_plate_recognition.ipynb](task3_plate_recognition/license_plate_recognition.ipynb), chọn kernel `.venv` rồi chạy tuần tự các cell. Đây là bản được viết từng bước, dùng affine crop xoay thẳng, CNN–BiLSTM Encoder và LSTM Decoder với AdditiveAttention. Kernel có thể chạy từ thư mục gốc repository hoặc `task3_plate_recognition/`.

Kết quả của notebook được lưu trực tiếp vào `task3_plate_recognition/outputs/`, gồm lịch sử training, learning curves, predictions, metrics và ảnh minh họa. Checkpoint tốt nhất được lưu tại `task3_plate_recognition/checkpoints/best.weights.h5`. Kết quả và checkpoint của lần chạy đã lưu được giữ nguyên khi dọn thư mục.

Mỗi task chỉ giữ một notebook chính, một thư mục `outputs/` và một thư mục `checkpoints/`; không chia thêm theo phiên bản. Checkpoints và dữ liệu gốc không được đưa lên Git.

Xem [quy chuẩn triển khai](PROJECT_GUIDELINES.md) và [dàn ý báo cáo](REPORT_STRUCTURE.md).
