# CẤU TRÚC BÁO CÁO CUỐI KỲ & PHÂN CÔNG VIẾT BÁO CÁO (GROUP 3)

> Tài liệu này quy định cấu trúc chi tiết của file báo cáo nộp cho giảng viên (**[`Final Major Assignment Report 2026.docx`](Final%20Major%20Assignment%20Report%202026.docx)**), ghi rõ nội dung cần viết ở từng mục, nguồn tài liệu tham khảo từ Slide bài giảng của cô, và phân công cụ thể cho **3 thành viên (Người A, Người B, Người C)**.

---

## BẢNG TỔNG HỢP PHÂN CÔNG VIẾT BÁO CÁO (CÂN BẰNG 100% GIỮA 3 NGƯỜI)

| Thành viên | Phần Lý thuyết phụ trách (Part 1) | Phần Thực nghiệm phụ trách (Part 2) | Phần Chung (Bìa, Kết luận, Tài liệu tham khảo) |
| :--- | :--- | :--- | :--- |
| **Người A** | **Mục 1.1:** Recurrent Neural Networks (RNN, GRU, LSTM, Deep RNN, BiRNN) | **Mục 1 (Task 1):** Đầy đủ các tiểu mục `1.1`, `1.2`, `1.3`, `1.4` | Điền Trang bìa (Cover Page) & Kiểm tra định dạng/số liệu dùng chung giữa Task 1 và Task 2 |
| **Người B** | **Mục 1.2:** Encoder–Decoder Architectures (Sequence-to-Sequence Models) | **Mục 2 (Task 2):** Đầy đủ các tiểu mục `2.1`, `2.2`, `2.3` + Công thức tính $R^2$, NSE, MAE, RMSE cho Seq2Seq | Đồng bộ bảng kết quả & biểu đồ của phần Time Series (Task 1 & Task 2) |
| **Người C** | **Mục 1.3:** Attention Mechanisms (Bahdanau, Luong, Self-Attention, Multi-Head Attention) | **Mục 3 (Task 3):** Đầy đủ các tiểu mục `3.1`, `3.2`, `3.3`, `3.4` | Viết **Part 3: Conclusion** & Tổng hợp **References** cho toàn bộ báo cáo |

---

## CHI TIẾT TỪNG MỤC TRONG BÁO CÁO (`Final Major Assignment Report 2026.docx`)

### TRANG BÌA (COVER PAGE) — *[Phụ trách: Người A]*
* **Trường / Khoa:** NATIONAL ECONOMICS UNIVERSITY – FACULTY OF MATHEMATICAL ECONOMICS
* **Môn học:** Course: Deep Learning – FINAL MAJOR ASSIGNMENT
* **Tên đề tài (TOPIC):**
  * *Intelligent Transportation System: Hourly Traffic Volume Forecasting and Automatic License Plate Recognition using Attention-based Deep Learning Models*
* **Giảng viên hướng dẫn (Instructor):** Dr. Nguyễn Thị Kim Ngân
* **Danh sách sinh viên (Students):** Điền Họ tên + Mã sinh viên của Người A, Người B, Người C.

---

### PART 1: THEORETICAL BACKGROUND (CƠ SỞ LÝ THUYẾT)

*(Yêu cầu của mẫu báo cáo: "Present the theoretical background of the methods used in your project, including Recurrent Neural Networks (RNNs), Encoder–Decoder architectures (Sequence-to-Sequence models), and Attention mechanisms.")*

#### 1.1. Recurrent Neural Networks (RNN, GRU, and LSTM) — *[Phụ trách: Người A]*
* **Nguồn tham khảo chính:** Slide `PDF Lectures/Chapter 7 - Recurrent Neural Network ‐ RNN.pdf`.
* **Nội dung cần trình bày:**
  1. **Đặc trưng dữ liệu chuỗi & Mạng RNN cơ bản (Slide 4–11):**
     * Khái niệm trạng thái ẩn (Hidden state $H_t$) lưu giữ thông tin quá khứ:
       $$H_t = \phi(X_t W_{xh} + H_{t-1} W_{hh} + b_h), \quad O_t = H_t W_{hq} + b_q$$
     * Hạn chế của RNN truyền thống: Hiện tượng triệt tiêu hoặc bùng nổ đạo hàm (*Vanishing / Exploding Gradients*) trên chuỗi dài (Slide 13–14).
  2. **Gated Recurrent Unit – GRU (Slide 16–21):**
     * Cơ chế cổng đặt lại (Reset gate $R_t$) và cổng cập nhật (Update gate $Z_t$), trạng thái ẩn ứng viên $\tilde{H}_t$ và cập nhật $H_t$.
  3. **Long Short-Term Memory – LSTM (Slide 23–28):**
     * Sơ đồ khối và công thức toán học của 3 cổng: Input gate ($I_t$), Forget gate ($F_t$), Output gate ($O_t$), ô nhớ (Memory cell $C_t = F_t \odot C_{t-1} + I_t \odot \tilde{C}_t$) và trạng thái ẩn ($H_t = O_t \odot \tanh(C_t)$).
  4. **Deep RNN & Bidirectional RNN (Slide 29–33):**
     * Xếp chồng nhiều tầng RNN/LSTM và mạng hai chiều (BiRNN) kết hợp trạng thái tiến $\overrightarrow{H}_t$ và lùi $\overleftarrow{H}_t$.

#### 1.2. Encoder–Decoder Architectures (Sequence-to-Sequence Models) — *[Phụ trách: Người B]*
* **Nguồn tham khảo chính:** Slide `PDF Lectures/Chapter 8 - Encoder-Decoder.pdf`.
* **Nội dung cần trình bày:**
  1. **Tổng quan kiến trúc Encoder–Decoder (Slide 4–7):**
     * Cấu trúc gồm 2 thành phần chính: **Encoder** (biến đổi chuỗi đầu vào có độ dài bất kỳ thành biểu diễn trạng thái nội tại / vector ngữ cảnh) và **Decoder** (sinh chuỗi đầu ra từng bước từ trạng thái đã mã hóa).
  2. **Mô hình toán học của Sequence-to-Sequence (Slide 8–9):**
     * **Encoder:** Với chuỗi đầu vào $x_1, \dots, x_T$, cập nhật trạng thái ẩn $h_t = f(x_t, h_{t-1})$ và tổng hợp thành vector ngữ cảnh (context vector) $c = q(h_1, \dots, h_T)$.
     * **Decoder:** Dự đoán xác suất có điều kiện $P(y_{t'} \mid y_1, \dots, y_{t'-1}, c)$ dựa trên trạng thái ẩn của Decoder $s_{t'} = g(y_{t'-1}, c, s_{t'-1})$.
  3. **Hàm mất mát và Chiến lược giải mã (Slide 10–14):**
     * Hàm mất mát (MSE cho dự báo chuỗi thời gian liên tục ở Task 2; Cross-Entropy với Softmax trên từ điển ký tự ở Task 3).
     * Phương pháp giải mã: **Greedy Search** (chọn token có xác suất cao nhất ở mỗi bước) và **Beam Search** (giữ $k$ chuỗi ứng viên tốt nhất).

#### 1.3. Attention Mechanisms — *[Phụ trách: Người C]*
* **Nguồn tham khảo chính:** Slide `PDF Lectures/Chapter 9 - Attention Mechanism.pdf`.
* **Nội dung cần trình bày:**
  1. **Động lực & Ý tưởng cốt lõi của Attention (Slide 2–4):**
     * Khắc phục nút thắt cổ chai (bottleneck) khi nén toàn bộ chuỗi dài vào một vector cố định duy nhất; cho phép mô hình tự động tập trung (attend) vào các phần quan trọng của đầu vào ở từng bước giải mã.
  2. **Khái niệm Query (Q), Key (K), Value (V) và Quy trình tính Attention (Slide 5–6):**
     * Vai trò của Key ($h_i$), Value ($h_i$), Query ($s_{t-1}$).
     * 4 bước tính: Điểm tương đồng $\text{score}(Q, K_i) \rightarrow$ Trọng số $\alpha_i = \text{softmax}(\text{score}(Q, K_i)) \rightarrow$ Vector ngữ cảnh $c_t = \sum_i \alpha_i V_i$.
  3. **Các công thức Attention phổ biến (Slide 12–20):**
     * **Bahdanau Attention (Additive Attention – Slide 13):** $e_{t,i} = v_a^T \tanh(W_s s_{t-1} + W_h h_i)$.
     * **Luong Attention (Multiplicative Attention – Slide 14):** Dot ($s_t^T h_i$), General ($s_t^T W_a h_i$), Concat.
     * **Self-Attention & Multi-Head Attention (Slide 15–20):** Công thức Scaled Dot-Product Attention $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ và ghép nhiều đầu $\text{MultiHead}(Q,K,V)$.

---

### PART 2: PRACTICAL IMPLEMENTATION (TRIỂN KHAI THỰC NGHIỆM)

---

#### 1. Task 1 – Forecasting a Single Future Time Point — *[Phụ trách: Người A]*
*(Lấy toàn bộ thông số và kết quả từ Notebook `task1_traffic_single_step/task1_single_step_forecasting.ipynb`)*

##### **1.1. Dataset Description** — *[Người A]*
* **Download link:** https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
* **Mô tả chi tiết bộ dữ liệu:**
  * Số lượng quan sát: `48,204` dòng.
  * Tần suất thu thập: Theo từng giờ (`1 time step = 1 hour`).
  * Khoảng thời gian: Từ `02/10/2012 09:00:00` đến `30/09/2018 23:00:00`.
  * Bảng mô tả 9 thuộc tính (`holiday`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `date_time`, `traffic_volume`).
* **Biến mục tiêu (`pred_column`):** `traffic_volume` (Lưu lượng phương tiện giao thông mỗi giờ).
* **Phân chia tập dữ liệu (70% / 15% / 15% theo thời gian):**
  * **Training set (70%):** Ghi rõ số lượng mẫu trước và sau khi cắt cửa sổ trượt `split_sequence`.
  * **Validation set (15%):** Ghi rõ số lượng mẫu.
  * **Test set (15%):** Ghi rõ số lượng mẫu.

##### **1.2. Problem Description** — *[Người A]*
* **Title:** *Two-Step-Ahead Hourly Interstate Traffic Volume Forecasting using Attention-based Recurrent Neural Networks*
* **Research objectives:** Xây dựng mô hình RNN/LSTM kết hợp cơ chế Attention để dự báo chính xác lưu lượng giao thông tại thời điểm cách 2 giờ phía trước ($t+2$).
* **Input of the problem:** Ma trận chuỗi lịch sử kích thước $(n\_steps \times d)$, chứa các giá trị quá khứ của `traffic_volume` và các biến thời tiết/thời gian từ $t - n\_steps + 1$ đến $t$.
* **Output of the problem:** Giá trị vô hướng $\hat{y}_{t+2}$ dự báo `traffic_volume` tại bước thời gian $t+2$ (`n_pred = 2`).
* **Summary of main steps:** Tóm tắt 4 bước: (1) Đọc và mã hóa biến phân loại bằng `LabelEncoder` / chuẩn hóa dữ liệu $\rightarrow$ (2) Chia 70/15/15 và tạo cửa sổ trượt với `n_pred = 2` $\rightarrow$ (3) Xây dựng và huấn luyện mạng RNN/LSTM + Attention $\rightarrow$ (4) Đánh giá trên tập Test bằng $R^2$, NSE, MAE, RMSE.

##### **1.3. Model Architecture and Design** — *[Người A]*
* Sơ đồ khối kiến trúc mô hình Task 1 (`Input` $\rightarrow$ `RNN/LSTM(return_sequences=True)` $\rightarrow$ `Attention / MultiHeadAttention` $\rightarrow$ `GlobalAveragePooling1D` $\rightarrow$ `Dense` $\rightarrow$ `Output(1)`).
* Bảng `model.summary()` (các tầng, Output Shape, số lượng tham số `Param #`).
* Bảng tổng hợp các siêu tham số (Hyperparameters): `n_steps`, `n_pred = 2`, số units ẩn, hàm kích hoạt, optimizer (`Adam`), learning rate, hàm loss (`MSE`), `batch_size`, `epochs`, callbacks.

##### **1.4. Experimental Results** — *[Người A]*
* Bảng kết quả đánh giá trên tập **Test set** với đủ 4 chỉ số: **$R^2$, NSE, MAE, RMSE**.
* Biểu đồ quá trình huấn luyện (Training Loss vs. Validation Loss qua các epochs).
* Biểu đồ so sánh giá trị thực tế (`Actual`) và giá trị dự báo (`Predicted`) trên tập Test cùng nhận xét.

---

#### 2. Task 2 – Forecasting Multiple Consecutive Future Time Points — *[Phụ trách: Người B]*
*(Lấy toàn bộ thông số và kết quả từ Notebook `task2_traffic_forecasting/traffic_forecasting.ipynb`)*

##### **2.1. Problem Description** — *[Người B]*
* **Title:** *Multi-Step Sequence-to-Sequence Interstate Traffic Volume Forecasting with Attention Mechanism*
* **Research objectives:** Sử dụng cùng bộ dữ liệu và biến mục tiêu `traffic_volume` như Task 1, xây dựng mạng **Encoder–Decoder (Sequence-to-Sequence)** kết hợp **Attention** để dự báo đồng thời lưu lượng giao thông cho **5 giờ liên tiếp tiếp theo** ($t+1, t+2, t+3, t+4, t+5$).
* **Input of the problem:** Chuỗi lịch sử $(n\_steps \times d)$ từ bước $t - n\_steps + 1$ đến $t$.
* **Output of the problem:** Vector chuỗi 5 giá trị liên tiếp $\hat{Y} = (\hat{y}_{t+1}, \hat{y}_{t+2}, \hat{y}_{t+3}, \hat{y}_{t+4}, \hat{y}_{t+5})$ (`n_pred = 5`).
* **Summary of main steps:** Tóm tắt quy trình: Kế thừa tập Train/Val/Test từ Task 1 $\rightarrow$ Tạo cửa sổ chuỗi đa bước (`n_pred = 5`) $\rightarrow$ Thiết kế mạng Encoder–Decoder + Attention $\rightarrow$ Huấn luyện và đánh giá đa bước trên tập Test.

##### **2.2. Model Architecture and Design** — *[Người B]*
* Sơ đồ kiến trúc **Encoder–Decoder + Attention** (`Encoder LSTM` $\rightarrow$ `RepeatVector(5)` $\rightarrow$ `Decoder LSTM` $\rightarrow$ `Attention` giữa Decoder và Encoder $\rightarrow$ `Concatenate` $\rightarrow$ `TimeDistributed(Dense(1))`).
* Bảng `model.summary()` và bảng siêu tham số huấn luyện.

##### **2.3. Experimental Results** — *[Người B]*
* **Trình bày công thức và phương pháp tính 4 chỉ số ($R^2$, NSE, MAE, RMSE) cho bài toán dự báo chuỗi Sequence-to-Sequence** *(đúng yêu cầu đề bài: "Students are required to research how these metrics are calculated and applied to sequence-to-sequence forecasting models")*:
  * Cách 1 – **Đánh giá toàn chuỗi (Overall / Flattened Evaluation):** Trải phẳng ma trận $(N_{\text{test}} \times 5)$ thành vector có độ dài $5 N_{\text{test}}$ để tính $R^2_{\text{overall}}, \text{NSE}_{\text{overall}}, \text{MAE}_{\text{overall}}, \text{RMSE}_{\text{overall}}$.
  * Cách 2 – **Đánh giá theo từng bước dự báo (Horizon-specific Evaluation tại $h \in \{1, 2, 3, 4, 5\}$):** Tính riêng $R^2_h, \text{NSE}_h, \text{MAE}_h, \text{RMSE}_h$ trên cột dự báo thứ $h$ (tương ứng với `Hour t+1` đến `Hour t+5`).
* Bảng kết quả thực nghiệm trên tập **Test set** (gồm dòng Overall và 5 dòng cho từng bước $t+1 \dots t+5$).
* Biểu đồ Loss và biểu đồ minh họa dự báo chuỗi 5 bước liên tiếp so với thực tế, phân tích xu hướng sai số tăng dần từ $t+1$ đến $t+5$.

---

#### 3. Task 3 – Image-to-Sequence Prediction — *[Phụ trách: Người C]*
*(Lấy toàn bộ thông số và kết quả từ Notebook `task3_plate_recognition/license_plate_recognition.ipynb`)*

##### **3.1. Dataset Description** — *[Người C]*
* **Download link:** https://huggingface.co/datasets/EZCon/taiwan-license-plate-recognition
* **Mô tả chi tiết bộ dữ liệu:**
  * **Tổng số lượng ảnh:** `2,589` ảnh.
  * **Nội dung ảnh:** Ảnh chụp biển số xe thực tế tại Đài Loan (ô tô và xe máy), thuộc chủ đề *License Plate Recognition* trong đề bài.
  * **Kích thước & Định dạng:** Ảnh màu RGB định dạng `.jpg`, đã được cắt gọn vùng biển số theo tọa độ hộp giới hạn `xywhr` và chuẩn hóa về kích thước cố định (ví dụ `64 x 128 x 3` hoặc `64 x 192 x 3`).
  * **Nhãn chuỗi đầu ra (`license_number` / `clean_sequence`):** Chuỗi ký tự gồm chữ cái in hoa (`A–Z`) và chữ số (`0–9`), độ dài từ 6 đến 7 ký tự (ví dụ `029BBJ`, `MYX6873`).
* **Phân chia tập dữ liệu (3 tập chuẩn):**
  * **Training set:** `1,812` ảnh (~70%).
  * **Validation set:** `518` ảnh (~20%).
  * **Test set:** `259` ảnh (~10%).

##### **3.2. Problem Description** — *[Người C]*
* **Title:** *Automatic Vehicle License Plate Recognition via CNN-Encoder and Attention-based RNN/LSTM-Decoder*
* **Research objectives:** Xây dựng mô hình Học sâu Image-to-Sequence nhận đầu vào là ảnh biển số xe và tự động sinh ra chuỗi ký tự chữ và số tương ứng.
* **Input of the problem:** Tensor ảnh màu RGB kích thước $(H \times W \times 3)$.
* **Output of the problem:** Chuỗi ký tự dự đoán $\hat{Y} = (\hat{c}_1, \hat{c}_2, \dots, \hat{c}_L)$ thuộc bộ từ điển 37 ký tự (`<pad>`, `0–9`, `A–Z`).
* **Summary of main steps:** (1) Cắt vùng biển số theo `xywhr` và chuẩn hóa kích thước ảnh $\rightarrow$ (2) Xây dựng từ điển ký tự (Vocabulary) và mã hóa chuỗi nhãn có padding $\rightarrow$ (3) Trích xuất chuỗi đặc trưng không gian bằng CNN Encoder và giải mã chuỗi ký tự bằng LSTM Decoder + Attention $\rightarrow$ (4) Đánh giá kết quả trên tập Test.

##### **3.3. Model Architecture and Design** — *[Người C]*
* Sơ đồ khối kiến trúc **CNN Encoder + RNN/LSTM Decoder + Attention**:
  * Khối **CNN Encoder** (`Conv2D` + `MaxPooling2D` + `Reshape` theo trục ngang của biển số).
  * Khối **RNN/LSTM Decoder + Attention** (`RepeatVector` + `LSTM` + `Attention` + `TimeDistributed(Dense(VOCAB_SIZE, activation='softmax'))`).
* Bảng `model.summary()` và bảng siêu tham số (`IMG_H`, `IMG_W`, `MAX_LEN`, `VOCAB_SIZE`, hàm loss `sparse_categorical_crossentropy`, optimizer `Adam`, `batch_size`, `epochs`).

##### **3.4. Experimental Results** — *[Người C]*
* Giải thích cách áp dụng 4 chỉ số **$R^2$, NSE, MAE, RMSE** trên chuỗi chỉ số token/ký tự dự đoán $\hat{Y} \in \{0..36\}^L$ so với chuỗi nhãn thực tế $Y \in \{0..36\}^L$, kết hợp với các độ đo nhận dạng chuỗi (**Character Accuracy** và **Sequence/Plate Accuracy**).
* Bảng kết quả trên tập **Test set (259 ảnh)**.
* Biểu đồ quá trình học (Loss / Accuracy) và hình ảnh minh họa trực quan các biển số xe trong tập Test kèm nhãn `Actual` vs. `Predicted`.

---

### PART 3: CONCLUSION & REFERENCES — *[Phụ trách tổng hợp: Người C (Người A & B gửi số liệu)]*

* **Part 3 – Conclusion:**
  * Tóm tắt kết quả đạt được của cả nhóm trên cả 3 Tasks (nêu bật các con số $R^2$, NSE, MAE, RMSE đạt được ở Task 1, Task 2 và Task 3).
  * Rút ra nhận xét về vai trò của cơ chế **Attention** khi kết hợp với RNN/LSTM và Encoder–Decoder (giúp mô hình tập trung vào các mốc thời gian/vùng không gian quan trọng và nâng cao độ chính xác).
* **References:**
  * Liệt kê các tài liệu tham khảo chuẩn (bài báo Bahdanau et al. 2015, Luong et al. 2015, Vaswani et al. 2017, nguồn bộ dữ liệu UCI Metro Interstate Traffic Volume và Hugging Face Taiwan License Plate Recognition).
