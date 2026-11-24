# QUY CHUẨN CODE PROJECT 2 – NHÓM 3 (DÀNH CHO THÀNH VIÊN & AI ASSISTANT)

> **ĐỊNH HƯỚNG CHO THÀNH VIÊN & AI ASSISTANT (Cursor, Copilot, ChatGPT, Claude, Antigravity):**
> File này giúp cả nhóm thống nhất đầu vào/đầu ra, thư viện và cách đánh giá giữa 3 Tasks, đồng thời giữ phong cách code **rõ ràng, trực quan, dễ đọc và dễ giải thích** dựa trên nền tảng các file trong thư mục `Code mẫu của cô/` (`LSTM_attention.py`, `LSTM_MultiHeadAttention.py`, `DL_Encoder_0911.ipynb`, `DL_pollution.ipynb`).
>
> **NGUYÊN TẮC KHI CODE & TỐI ƯU KẾT QUẢ:**
> 1. **Giữ cấu trúc mạch lạc, vừa tầm môn học:** Code viết tuần tự theo từng bước trong Notebook (Đọc dữ liệu $\rightarrow$ Tiền xử lý $\rightarrow$ Tạo chuỗi `split_sequences` $\rightarrow$ Xây dựng model Keras $\rightarrow$ Train & Đánh giá). Tránh viết hệ thống OOP phức tạp hay chia quá nhiều class/file phụ không cần thiết.
> 2. **Khuyến khích tinh chỉnh để kết quả tốt hơn:** Dựa trên sườn code mẫu của cô, các thành viên và AI **hoàn toàn có thể chủ động cải tiến** để tăng điểm `R²`, `NSE` và giảm `MAE`, `RMSE`, ví dụ:
>    * Dùng `MinMaxScaler` hoặc `StandardScaler` để chuẩn hóa dữ liệu trước khi đưa vào mạng (và `inverse_transform` khi tính metrics).
>    * Trích xuất thêm cột `hour` từ `date_time`, thử nghiệm độ dài cửa sổ `n_steps` (ví dụ `3`, `6`, `12`, `24`), hoặc chọn `LSTM` / `GRU` / `Bidirectional`.
>    * Điều chỉnh số tầng, số units, thêm `Dropout`, `BatchNormalization`, `EarlyStopping`, `ReduceLROnPlateau`, hoặc thử nghiệm giữa `Attention()` và `MultiHeadAttention()`.
> 3. **Mỗi Task tập trung làm tốt 1 mô hình chính:** Đề bài chỉ yêu cầu mỗi Task xây dựng **1 mô hình** có tích hợp Attention đạt kết quả tốt (không bắt buộc phải chạy nhiều mô hình để so sánh, trừ khi thành viên muốn thử nghiệm thêm để chọn ra cấu hình tốt nhất).

---

## 1. PHÂN CÔNG 3 NGƯỜI (A, B, C) & CẤU TRÚC THƯ MỤC

* **Người A – Task 1 (`task1_traffic_single_step/task1_single_step_forecasting.ipynb`):**
  * Dự báo 1 điểm thời gian trong tương lai cách 2 bước (`n_pred = 2`, tức dự báo tại thời điểm $t+2$) trên bộ dữ liệu `Metro_Interstate_Traffic_Volume.csv` bằng mạng **RNN/LSTM + Attention** (dựa trực tiếp trên file mẫu `Code mẫu của cô/LSTM_attention.py`).
* **Người B – Task 2 (`task2_traffic_forecasting/traffic_forecasting.ipynb`):**
  * Dự báo chuỗi 5 điểm thời gian liên tiếp tiếp theo (`n_pred = 5`, từ $t+1$ đến $t+5$) trên cùng bộ dữ liệu `Metro_Interstate_Traffic_Volume.csv` bằng mạng **Encoder–Decoder (Seq2Seq) + Attention** (dựa trực tiếp trên file mẫu `Code mẫu của cô/DL_Encoder_0911.ipynb` và `DL_pollution.ipynb`).
* **Người C – Task 3 (`task3_plate_recognition/license_plate_recognition.ipynb`):**
  * Dự đoán chuỗi ký tự biển số xe từ ảnh (`data/raw/task3/`) bằng mạng **CNN Encoder + RNN/LSTM Decoder + Attention** theo đúng phong cách Keras đơn giản của cô.

---

## 2. CÔNG THỨC 4 CHỈ SỐ ĐÁNH GIÁ BẮT BUỘC (`R²`, `NSE`, `MAE`, `RMSE`)

Đề bài yêu cầu cả 3 Tasks đều in ra 4 chỉ số: **`R²`, `NSE`, `MAE`, `RMSE`**.
Trong code mẫu của cô đã dùng:
* `mse, mae = model.evaluate(X_test, y_test, verbose=0)` $\rightarrow$ `RMSE = sqrt(mse)`
* `R2 = r2_score(y_test, y_pred)`
* Chỉ số **NSE (Nash–Sutcliffe Efficiency)** tính thêm bằng 2 dòng numpy đơn giản:
  ```python
  # Công thức NSE: 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)
  nse = 1 - (np.sum((y_test.reshape(-1) - y_pred.reshape(-1))**2) / np.sum((y_test.reshape(-1) - np.mean(y_test.reshape(-1)))**2))
  ```

---

## 3. CODE KHUNG CHUẨN CHO TASK 1 (NGƯỜI A) – DỰA TRÊN `LSTM_attention.py` & `DL_pollution.ipynb`

Notebook của **Người A (Task 1)** chỉ cần chia làm **4–5 cells ngắn gọn** như sau:

### Cell 1: Đọc dữ liệu, Tiền xử lý và chia Train (70%) / Val (15%) / Test (15%)
*(Dựa theo sườn của `DL_pollution.ipynb` và `DL_Encoder_0911.ipynb`. Có thể dùng thêm `MinMaxScaler` / `StandardScaler` hoặc trích thêm cột `hour` từ `date_time` nếu giúp mô hình hội tụ tốt hơn, miễn là Người A và Người B thống nhất cùng cách chia 70% / 15% / 15% để khớp số mẫu trong báo cáo)*

```python
import numpy as np
from numpy import sqrt, asarray
from pandas import read_csv
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Đọc file, lấy các cột thuộc tính (không lấy date_time), đặt traffic_volume ở đầu (pred_col = 0)
filename = '../data/raw/task2/Metro_Interstate_Traffic_Volume.csv'
all_attributes = [
    'traffic_volume', 'holiday', 'temp', 'rain_1h',
    'snow_1h', 'clouds_all', 'weather_main', 'weather_description'
]
df = read_csv(filename, usecols=all_attributes, encoding='utf-8')[all_attributes]

# 2. Chuyển các cột chuỗi sang số nguyên bằng LabelEncoder
for col in ['holiday', 'weather_main', 'weather_description']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# 3. Lấy mảng giá trị float32
data = df.values.astype('float32')
print(data[:5])

# 4. Chia Train (70%) - Val (15%) - Test (15%)
n = len(data)
n_train = int(n * 0.70)
n_val = int(n * 0.15)

train_data = data[:n_train]
val_data = data[n_train : n_train + n_val]
test_data = data[n_train + n_val:]

print(f"Tổng số mẫu: {n}")
print(f"Tập train (70%): {train_data.shape}")
print(f"Tập val (15%): {val_data.shape}")
print(f"Tập test (15%): {test_data.shape}")
```

### Cell 2: Cắt chuỗi `split_sequence` cho Task 1 (Dự báo 1 điểm tại $t+2$, tức `n_pred = 2`)
*(Copy y nguyên hàm `split_sequence` từ `Code mẫu của cô/LSTM_attention.py` dòng 12–20)*

```python
def split_sequence(sequence, n_steps, n_pred, pred_col):
    X, y = list(), list()
    for i in range(len(sequence) - (n_steps + n_pred) + 1):
        seq_x = sequence[i : i + n_steps, :]
        seq_y = sequence[i + n_steps + n_pred - 1, pred_col]
        X.append(seq_x)
        y.append(seq_y)
    return asarray(X), asarray(y)

n_steps = 3      # Có thể để 3 như code mẫu của cô, hoặc tăng lên 6, 12, 24 để kết quả tốt hơn
n_pred = 2       # Đề bài Task 1: "two time steps ahead of the current time"
pred_col = 0     # Cột 'traffic_volume'

X_train, y_train = split_sequence(train_data, n_steps, n_pred, pred_col)
X_val, y_val = split_sequence(val_data, n_steps, n_pred, pred_col)
X_test, y_test = split_sequence(test_data, n_steps, n_pred, pred_col)

print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val:", X_val.shape, "y_val:", y_val.shape)
print("X_test:", X_test.shape, "y_test:", y_test.shape)
```

### Cell 3: Xây dựng mô hình RNN/LSTM + Attention, Huấn luyện & Đánh giá
*(Dựa trực tiếp trên `Code mẫu của cô/LSTM_attention.py` dòng 58–88 kết hợp callbacks từ `DL_pollution.ipynb`)*

```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, SimpleRNN, LSTM, Dense, Attention, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# Dùng SimpleRNN hoặc LSTM có return_sequences=True
rnn_output = LSTM(100, activation='relu', kernel_initializer='he_normal', return_sequences=True)(inputs)

# Attention: Query = Value = RNN output (theo đúng LSTM_attention.py của cô)
attention_output = Attention()([rnn_output, rnn_output])

# Tổng hợp thông tin theo thời gian
x = GlobalAveragePooling1D()(attention_output)

# Dense layers
x = Dense(20, activation='relu', kernel_initializer='he_normal')(x)
outputs = Dense(1)(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

model.fit(
    X_train, y_train,
    epochs=50, batch_size=32, verbose=1,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr]
)

# Đánh giá trên tập Test
mse, mae = model.evaluate(X_test, y_test, verbose=0)
y_pred = model.predict(X_test, verbose=0).reshape(-1)

r2 = r2_score(y_test, y_pred)
nse = 1 - (np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2))

print('RMSE: %.3f, MAE: %.3f, R2: %.4f, NSE: %.4f' % (sqrt(mse), mae, r2, nse))
```

---

## 4. CODE KHUNG CHUẨN CHO TASK 2 (NGƯỜI B) – DỰA TRÊN `DL_Encoder_0911.ipynb` & `DL_pollution.ipynb`

Notebook của **Người B (Task 2)** dùng **cùng Cell 1** với Người A, sau đó viết tiếp 2 cells theo đúng `DL_Encoder_0911.ipynb` và phần `# TASK 2` của `DL_pollution.ipynb`:

### Cell 2: Cắt chuỗi `split_sequences` cho Task 2 (Dự báo 5 bước liên tiếp `n_pred = 5`)
*(Copy y nguyên hàm `split_sequences` từ `DL_Encoder_0911.ipynb` dòng 87–92)*

```python
def split_sequences(data, n_steps, n_pred, pred_col):
    X, y = [], []
    for i in range(len(data) - n_steps - n_pred + 1):
        X.append(data[i : i + n_steps, :])
        y.append(data[i + n_steps : i + n_steps + n_pred, pred_col])
    return asarray(X, dtype=np.float32), asarray(y, dtype=np.float32)

n_steps = 3      # Hoặc 6, 12, 24 (thống nhất cùng Người A)
n_pred = 5       # Đề bài Task 2: "next five consecutive time steps"
pred_col = 0     # Cột 'traffic_volume'

X_train, y_train = split_sequences(train_data, n_steps, n_pred, pred_col)
X_val, y_val = split_sequences(val_data, n_steps, n_pred, pred_col)
X_test, y_test = split_sequences(test_data, n_steps, n_pred, pred_col)

# Reshape y thành (samples, n_pred, 1) như Cell 3 của DL_Encoder_0911.ipynb
y_train = y_train.reshape(y_train.shape[0], n_pred, 1)
y_val = y_val.reshape(y_val.shape[0], n_pred, 1)
y_test = y_test.reshape(y_test.shape[0], n_pred, 1)

print("X_train:", X_train.shape, "y_train:", y_train.shape)
```

### Cell 3: Mô hình Encoder–Decoder + Attention & Đánh giá 5 bước
*(Kết hợp cấu trúc `RepeatVector` + `TimeDistributed(Dense(1))` của `DL_Encoder_0911.ipynb` với layer `Attention()` của `LSTM_attention.py`, và in kết quả theo đúng vòng lặp `for hour in range(n_pred):` trong `DL_pollution.ipynb` dòng 422–438)*

```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, SimpleRNN, LSTM, Dense, RepeatVector, TimeDistributed, Attention, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# Encoder
enc_out = LSTM(100, activation='relu', return_sequences=True)(inputs)
enc_last = enc_out[:, -1, :]

# Repeat context vector cho n_pred = 5 bước
dec_in = RepeatVector(n_pred)(enc_last)

# Decoder
dec_out = LSTM(100, activation='relu', return_sequences=True)(dec_in)

# Attention giữa Decoder (Query) và Encoder (Value/Key)
attn_out = Attention()([dec_out, enc_out])
concat_out = Concatenate()([dec_out, attn_out])

# Output
outputs = TimeDistributed(Dense(1))(concat_out)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

model.fit(
    X_train, y_train,
    epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr]
)

# Đánh giá Overall (giống DL_Encoder_0911.ipynb & DL_pollution.ipynb)
mse, mae = model.evaluate(X_test, y_test, verbose=0)
y_pred = model.predict(X_test, verbose=0)

y_true_flat = y_test.reshape(-1)
y_pred_flat = y_pred.reshape(-1)
r2_overall = r2_score(y_true_flat, y_pred_flat)
nse_overall = 1 - (np.sum((y_true_flat - y_pred_flat)**2) / np.sum((y_true_flat - np.mean(y_true_flat))**2))

print('\nOverall (5 steps):')
print('MSE: %.3f, RMSE: %.3f, MAE: %.3f, R2: %.4f, NSE: %.4f' % (mse, sqrt(mse), mae, r2_overall, nse_overall))

# Đánh giá từng bước t+1 .. t+5 (giống DL_pollution.ipynb dòng 422-433)
for hour in range(n_pred):
    y_true_h = y_test[:, hour, 0]
    y_pred_h = y_pred[:, hour, 0]
    mse_h = mean_squared_error(y_true_h, y_pred_h)
    mae_h = mean_absolute_error(y_true_h, y_pred_h)
    r2_h = r2_score(y_true_h, y_pred_h)
    nse_h = 1 - (np.sum((y_true_h - y_pred_h)**2) / np.sum((y_true_h - np.mean(y_true_h))**2))
    print(f"Hour t+{hour + 1}: RMSE: {sqrt(mse_h):.3f}, MAE: {mae_h:.3f}, R2: {r2_h:.4f}, NSE: {nse_h:.4f}")
```

---

## 5. CODE KHUNG CHUẨN CHO TASK 3 (NGƯỜI C) – ĐƠN GIẢN THEO ĐÚNG PHONG CÁCH CỦA CÔ

Với **Task 3 (Image-to-Sequence trên bộ ảnh biển số xe `data/raw/task3/`)**, **Người C** cũng giữ đúng cấu trúc ngắn gọn 3–4 cells bằng Keras (`Conv2D` Encoder + `RepeatVector` + `LSTM` Decoder + `Attention` + `TimeDistributed(Dense)`), không viết code rườm rà:

### Cell 1: Đọc ảnh biển số đã crop và mã hóa chuỗi ký tự biển số thành số
```python
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from numpy import sqrt

base_dir = '../data/raw/task3'
df = pd.read_csv(os.path.join(base_dir, 'labels.csv'))

# Từ điển ký tự đơn giản: 0 = <pad>, 1..36 = '0'..'9', 'A'..'Z'
chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
idx_to_char = {i + 1: c for i, c in enumerate(chars)}
idx_to_char[0] = ''

IMG_H, IMG_W = 64, 128
MAX_LEN = 7      # Độ dài chuỗi biển số tối đa (bỏ dấu '-')
VOCAB_SIZE = len(chars) + 1  # 37

def load_split(split_name):
    sub = df[df['split'] == split_name]
    X, y = [], []
    for _, row in sub.iterrows():
        img_path = os.path.join(base_dir, row['relative_path'])
        im = Image.open(img_path).convert('RGB').resize((IMG_W, IMG_H))
        X.append(np.asarray(im, dtype=np.float32) / 255.0)

        seq_str = str(row['clean_sequence']).strip()[:MAX_LEN]
        seq_idx = [char_to_idx.get(c, 0) for c in seq_str]
        seq_idx += [0] * (MAX_LEN - len(seq_idx))
        y.append(seq_idx)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32)

X_train, y_train = load_split('train')
X_val, y_val = load_split('validation')
X_test, y_test = load_split('test')

print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)
```

### Cell 2: Mô hình CNN Encoder + LSTM Decoder + Attention
```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Reshape, Dense,
    LSTM, RepeatVector, TimeDistributed, Attention, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

inputs = Input(shape=(IMG_H, IMG_W, 3))

# 1. CNN Encoder trích xuất đặc trưng ảnh
x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
x = MaxPooling2D((2, 2))(x)
x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = MaxPooling2D((2, 2))(x)
x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = MaxPooling2D((2, 2))(x)   # Output shape: (None, 8, 16, 128)

# Biến bản đồ đặc trưng CNN thành chuỗi theo chiều ngang ảnh (16 bước, mỗi bước 8*128 đặc trưng)
enc_seq = Reshape((16, 8 * 128))(x)
enc_out = LSTM(128, return_sequences=True)(enc_seq)

# 2. LSTM Decoder + Attention sinh chuỗi MAX_LEN = 7 ký tự
dec_in = RepeatVector(MAX_LEN)(enc_out[:, -1, :])
dec_out = LSTM(128, return_sequences=True)(dec_in)

attn_out = Attention()([dec_out, enc_out])
concat_out = Concatenate()([dec_out, attn_out])

outputs = TimeDistributed(Dense(VOCAB_SIZE, activation='softmax'))(concat_out)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

model.fit(
    X_train, y_train,
    epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr]
)
```

### Cell 3: Dự đoán và Tính 4 chỉ số (`R²`, `NSE`, `MAE`, `RMSE`) + Độ chính xác chuỗi
```python
y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=-1)

# Tính R2, NSE, MAE, RMSE trên chuỗi mã ký tự dự đoán vs thực tế (theo yêu cầu đề bài)
y_t_flat = y_test.reshape(-1).astype(np.float32)
y_p_flat = y_pred.reshape(-1).astype(np.float32)

mse = mean_squared_error(y_t_flat, y_p_flat)
mae = mean_absolute_error(y_t_flat, y_p_flat)
r2 = r2_score(y_t_flat, y_p_flat)
nse = 1 - (np.sum((y_t_flat - y_p_flat)**2) / np.sum((y_t_flat - np.mean(y_t_flat))**2))

print('RMSE: %.3f, MAE: %.3f, R2: %.4f, NSE: %.4f' % (sqrt(mse), mae, r2, nse))

# In thử 5 biển số đầu tiên trong tập Test
for i in range(5):
    true_str = ''.join(idx_to_char[idx] for idx in y_test[i])
    pred_str = ''.join(idx_to_char[idx] for idx in y_pred[i])
    print(f"Sample {i+1} | Actual: {true_str} | Predicted: {pred_str}")
```
