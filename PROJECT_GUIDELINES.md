# Quy chuẩn triển khai — Nhóm 3

## Phạm vi và nguồn thống nhất

Kế hoạch cập nhật do nhóm cung cấp chỉ gồm **Task 2 và Task 3**; không triển khai Task 1. Phân công dùng tên **Đông, Trang, Thư** thay cho A/B/C. Đề bài PDF và mẫu Word gốc là tài liệu tham khảo; phạm vi task áp dụng theo cập nhật của cô mà nhóm đã ghi trong kế hoạch.

Giữ code tuần tự trong notebook, rõ đầu vào/đầu ra, dễ giải thích theo code mẫu tại `Code mẫu của cô/`. Không xây hệ thống class/file phức tạp khi chưa cần. Hai task hiện được triển khai bằng TensorFlow/Keras.

## Phân công

| Thành viên | Task 2 | Task 3 | Báo cáo |
| --- | --- | --- | --- |
| Trang | Phụ trách CSV, chia tập, tạo mẫu 24 → 5, LSTM Encoder–Decoder + Attention, metric | Chạy thử ảnh đã cắt; kiểm tra ID → chuỗi và nhãn thật | Quy trình, kiến trúc, kết quả Task 2 |
| Đông | Kiểm tra timestamp của vài cửa sổ; thử trường hợp thiếu một giờ | Phụ trách đọc dữ liệu, crop, mã hóa, mô hình CNN–LSTM, huấn luyện và xuất dự đoán | Xử lý ảnh, kiến trúc Task 3 |
| Thư | Vẽ thực tế/dự báo từ bảng của Trang; kiểm tra thời gian và đơn vị | Tính tỷ lệ đúng cả biển; chọn ví dụ đúng/sai | Đánh giá Task 3, mô tả dataset và số mẫu, ghép báo cáo |

Mỗi lần bàn giao cần có một mẫu thật đã chạy, đầu vào, nhãn và dự đoán; không ghi số liệu giả vào báo cáo.

## Task 2 — Trang

Notebook: `task2_traffic_forecasting/traffic_forecasting.ipynb`.

1. Đọc `data/raw/task2/Metro_Interstate_Traffic_Volume.csv`, parse `date_time`, sắp xếp theo thời gian. Mô hình hiện dùng `traffic_volume`, `temp`, `rain_1h`, `snow_1h`, `clouds_all` (5 feature).
2. Thống kê timestamp trùng và giờ bị thiếu. Kiểm tra giá trị mục tiêu ở các dòng trùng trước khi chốt cách gộp; ghi rõ quyết định trong notebook. Không coi mỗi dòng CSV là một giờ riêng biệt khi timestamp trùng.
3. Chia dữ liệu theo thời gian: train 70%, validation 15%, test 15%. Fit scaler trên train, dùng cùng scaler cho validation/test. Bản đầu tạo cửa sổ riêng trong mỗi tập để không vượt ranh giới chia tập.
4. Mỗi mẫu gồm **29 timestamp liền nhau**, cách nhau đúng 1 giờ: 24 đầu vào và 5 nhãn. Loại mẫu đi qua giờ thiếu; không nối hai đoạn rời nhau. Đầu vào `X`: `(N, 24, 5)`; nhãn `y`: `(N, 5, 1)`.
5. Quy ước tạm thời: giờ cuối đầu vào là `t`, nhãn là `t+1` đến `t+5`. Ví dụ đầu vào kết thúc 09:00, nhãn là 10:00–14:00. Cần đối chiếu quy ước này với cô vì cụm “starting from the current time step” trong PDF có thể được hiểu khác.
6. Kiến trúc: `Input → LSTM Encoder(return_sequences=True) → context cuối → RepeatVector(5) → LSTM Decoder(return_sequences=True) → Attention(query=decoder, value/key=encoder) → Concatenate → TimeDistributed(Dense(1))`. Attention cho ra ngữ cảnh riêng ở mỗi bước dự báo.
7. Huấn luyện với MSE, Adam, EarlyStopping khôi phục trọng số tốt nhất; chỉ dùng validation để chọn cấu hình. Ghi seed, phiên bản thư viện, siêu tham số và lịch sử loss.
8. Inverse transform nhãn/dự đoán trước khi tính metric để MAE/RMSE ở đơn vị số xe. Tính cả overall (trải phẳng) và riêng 5 horizon. Không dùng test để chọn mô hình.

### Metric dự báo

Với sai số `e = y_true - y_pred`:

- `MAE = mean(abs(e))`.
- `RMSE = sqrt(mean(e ** 2))`.
- `R² = 1 - sum(e ** 2) / sum((y_true - mean(y_true)) ** 2)`.
- `NSE` dùng cùng biểu thức trên cho cùng tập giá trị và cách gộp, nên bằng R² trong trường hợp này. Nếu mẫu số bằng 0, ghi không xác định thay vì chia cho 0.

### Đầu ra bàn giao

Lưu trong `task2_traffic_forecasting/outputs/`:

- `test_metrics.csv`: `scope, R2, NSE, MAE, RMSE`, gồm overall và `t+1`…`t+5`.
- `test_predictions.csv`: `sample_id, horizon, target_time, actual, predicted`; một dòng cho mỗi mẫu và horizon, giá trị ở đơn vị số xe. Thư lọc một horizon rồi sắp xếp theo `target_time` để vẽ.
- `training_history.csv`: epoch, loss và val_loss.
- Biểu đồ loss, thực tế/dự báo; thống kê số dòng và số cửa sổ từng tập trong notebook.

Task 2 đã được chạy lại đầy đủ với 5 feature: 50 epochs, chọn weights ở epoch 50. Bộ `outputs/` hiện có metric, prediction đầy đủ, training history, metadata và các biểu đồ từ cùng lượt chạy. Model và preprocessing được lưu trong `checkpoints/`, không đưa lên Git. Các cell tương ứng tự cập nhật CSV/PNG khi chạy lại; cập nhật nhận xét và báo cáo theo output mới.

## Task 3 — Đông chính, Trang và Thư làm chéo

Notebook chính để nộp: `task3_plate_recognition/license_plate_recognition_final.ipynb`.
Baseline tham khảo: `task3_plate_recognition/license_plate_recognition_baseline.ipynb`.

Kernel của Task 3 phải chạy từ `task3_plate_recognition/` để đường dẫn dữ liệu tương đối hoạt động. Notebook final hiện hiển thị kết quả nhưng không tự lưu CSV/hình/model; bộ artifact đã commit là snapshot riêng của lượt chạy final. EarlyStopping khôi phục weights tốt nhất trong bộ nhớ, không nạp từ file checkpoint.

Lượt chạy final được ghi nhận: 50 epochs, epoch tốt nhất 47; validation 482/518 (93,05%, CER 1,96%), test 239/259 (92,28%, CER 1,93%). R²/NSE one-hot 0,959306; MAE 0,001070; RMSE 0,032712. Lấy các số này từ CSV và output notebook, không dùng số liệu của bản cũ.

- Giữ train/validation/test từ dataset; thống kê số ảnh thực tế, không tự chia lại khi chưa có lý do.
- Dùng `xywhr` để crop; xác minh quy ước tọa độ/góc của nguồn trước khi cắt. Hiển thị ảnh gốc, ảnh crop và `license_number` để kiểm tra.
- Chuẩn hóa kích thước ảnh và cách xử lý dấu `-` nhất quán. Dùng token kết thúc chuỗi và padding; bỏ qua vị trí padding khi tính loss.
- Mô hình final dùng CNN–BiLSTM Encoder, LSTM Decoder và additive Attention. Loss bỏ qua padding; greedy decoding dừng tại token kết thúc.
- Khi bàn giao, giữ bảng nhãn thật/dự đoán cùng ID ảnh trong `task3_plate_recognition/outputs/` để Trang kiểm tra giải mã và Thư tính **plate accuracy**, **CER**. Notebook hiện chưa tự xuất các bảng này; phải kiểm tra artifact thuộc đúng lượt chạy trước khi sử dụng.
- Plate accuracy và CER là metric nhận dạng chính. Báo cáo hiện thêm R²/NSE/MAE/RMSE phụ trợ trên biểu diễn one-hot đã căn chỉnh vị trí; giải thích giới hạn của cách biểu diễn này và không coi ID ký tự là đại lượng có khoảng cách số học tự nhiên. Xác nhận với cô nếu rubric yêu cầu cách diễn giải khác.

## Kiểm tra trước khi phát hành

- Đối chiếu số liệu báo cáo với artifact của từng lượt chạy; ghi rõ split, đơn vị và cách tính metric.
- Không đưa dữ liệu raw, môi trường `.venv`, checkpoint, walkthrough cá nhân hoặc notebook improved lên Git.
- Task 3 dùng `license_plate_recognition_final.ipynb` làm notebook chính; baseline chỉ để tham khảo.
- Kiểm tra lại đường dẫn notebook, output và checkpoint trong README/báo cáo trước khi phát hành.

Cả ba phải lần theo được một mẫu thật: timestamp → cửa sổ → dự báo ở Task 2; ảnh gốc → crop → ID → chuỗi ở Task 3. Mỗi người giải thích được biến đang chứa gì, shape, tác dụng từng bước và kết quả đi đâu tiếp.
