# Dàn ý báo cáo — Nhóm 3 (Đông, Trang, Thư)

Phạm vi cập nhật: **Task 2 và Task 3**. Giữ nhãn Task 2/Task 3, bỏ nội dung thực nghiệm Task 1 khỏi báo cáo nộp. File `Final Major Assignment Report 2026.docx` là mẫu gốc, chưa được chỉnh sửa. Dàn ý dưới đây hướng dẫn biên soạn theo phạm vi mới; đối chiếu mẫu khi ghép bản cuối.

## Phân công theo kế hoạch nhóm

- **Trang:** quy trình, kiến trúc và kết quả Task 2.
- **Đông:** quy trình xử lý ảnh và kiến trúc Task 3.
- **Thư:** mô tả dataset, số mẫu các tập, đánh giá Task 3 và ghép báo cáo.
- **Cả nhóm:** thống nhất lý thuyết, kết luận và tài liệu tham khảo; rà soát số liệu và định dạng. Kế hoạch chưa giao riêng từng mục lý thuyết cho từng người.

## Trang bìa

- Điền trường, khoa, môn học và giảng viên theo mẫu gốc.
- Đề tài: **Multi-Step Traffic Volume Forecasting and License Plate Recognition Using Deep Learning**.
- Thành viên: Đông, Trang, Thư; bổ sung họ tên đầy đủ và mã sinh viên trước khi nộp.

## Part 1 — Theoretical Background

1. RNN, GRU, LSTM: xử lý chuỗi, trạng thái ẩn/ô nhớ, giới hạn của RNN cơ bản. Tham khảo bài giảng Chapter 7.
2. Encoder–Decoder: vai trò encoder/decoder, dự báo chuỗi giá trị liên tục và sinh chuỗi ký tự. Tham khảo Chapter 8.
3. Attention: query/key/value, trọng số và vector ngữ cảnh; chỉ rõ cách dùng trong mô hình thực tế. Tham khảo Chapter 9.

Không khẳng định Attention cải thiện điểm nếu chưa có thực nghiệm so sánh.

## Part 2 — Practical Implementation

### Task 2 — Multi-Step Time Series Forecasting

**Dataset Description — Thư tổng hợp, Trang cung cấp thống kê.**

- Nguồn Metro Interstate Traffic Volume (UCI); mục tiêu `traffic_volume`.
- Mô hình dùng 5 feature đầu vào: `traffic_volume`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`.
- Thống kê số dòng gốc, giờ trùng/thiếu, cách xử lý, khoảng thời gian và số dòng sau xử lý.
- Bảng train/validation/test theo thời gian, gồm khoảng thời gian và số cửa sổ thực tế sau khi lọc giờ thiếu. Không coi số dòng CSV là số giờ duy nhất.

**Problem Description — Trang.**

- Đầu vào 24 giờ lịch sử, đầu ra 5 giờ liên tiếp; ví dụ timestamp thật từ notebook.
- Nêu quy ước t+1…t+5 đang dùng và xác nhận với cô trước khi chốt.
- Chuẩn hóa chỉ fit trên train; tạo cửa sổ không đi qua khoảng thiếu và không vượt ranh giới tập.

**Model Architecture and Design — Trang.**

- Sơ đồ LSTM Encoder → RepeatVector(5) → LSTM Decoder → cross-attention với encoder → Concatenate → TimeDistributed(Dense(1)).
- Shape đầu vào `(N, 24, 5)`, đầu ra `(N, 5, 1)`; `model.summary()`, siêu tham số, optimizer, loss, callbacks và seed thực tế.

**Experimental Results — Trang; Thư hỗ trợ biểu đồ.**

- Công thức R², NSE, MAE, RMSE; giải thích overall và từng horizon. Với cùng dữ liệu/cách gộp, R² và NSE theo công thức đang dùng bằng nhau.
- Bảng 6 dòng: overall, t+1, t+2, t+3, t+4, t+5; MAE/RMSE ở đơn vị số xe sau inverse transform.
- Kết quả lần chạy lại notebook 5 feature: overall R²/NSE 0,9667; MAE 229,84 và RMSE 360,83 xe/giờ. Dùng `task2_traffic_forecasting/outputs/test_metrics.csv` và prediction đầy đủ cùng lượt chạy; model có 51.073 tham số, epoch tốt nhất 50/50.
- Biểu đồ train/validation loss; thực tế/dự báo cho một horizon có timestamp và đơn vị. Dùng output đã chạy, không viết trước kết luận sai số tăng theo horizon.

### Task 3 — Image-to-Sequence Prediction

**Dataset Description — Thư tổng hợp, Đông cung cấp thống kê.**

- Nguồn Taiwan License Plate Recognition; số ảnh train/validation/test thực tế, kích thước ảnh và nhãn.
- Giữ cách chia của nguồn; ghi các ảnh bị loại và lý do nếu có.

**Problem Description, Preprocessing, Model — Đông.**

- Ảnh gốc → crop theo `xywhr` → resize/chuẩn hóa → CNN–BiLSTM Encoder → additive Attention + LSTM Decoder → chuỗi.
- Minh họa crop với nhãn, từ điển ký tự, xử lý dấu gạch ngang, token kết thúc, padding và mask loss.
- Sơ đồ, `model.summary()` và siêu tham số từ mô hình chạy thực tế; mô tả Attention nếu dùng.

**Experimental Results — Thư; Trang kiểm tra giải mã.**

- Plate accuracy và CER; quy tắc chuẩn hóa nhãn thật/dự đoán phải giống nhau.
- Plate accuracy và CER là kết quả nhận dạng chính. Báo cáo hiện thêm R²/NSE/MAE/RMSE trên chuỗi one-hot căn chỉnh vị trí; giải thích đây là metric phụ trợ, nhạy với cách căn chỉnh và không coi ID ký tự là đại lượng có khoảng cách số học tự nhiên. Xác nhận với cô nếu rubric yêu cầu cách diễn giải khác.
- Bảng test, loss, ảnh đọc đúng/sai kèm nhãn thật/dự đoán. Trang chạy thử vài ảnh và lần theo ID → chuỗi.
- Dùng notebook `license_plate_recognition_final.ipynb`: epoch tốt nhất 47, validation 482/518, test 239/259; accuracy test 92,28%, CER 1,93%.
- Metric one-hot: R²/NSE 0,959306; MAE 0,001070; RMSE 0,032712; 1.970 vị trí, 72.890 phần tử nhị phân.
- Mô tả đúng EarlyStopping khôi phục weights trong bộ nhớ; notebook không lưu/nạp checkpoint hoặc tự xuất CSV/hình.
- Nêu hạn chế ảnh trùng giữa các split và việc test đã được xem trong các thí nghiệm trước. Baseline chỉ để tham khảo, không kết luận đóng góp riêng từng kỹ thuật.


## Part 3 — Conclusion and References

- Tổng hợp kết quả thật của **hai task**, hạn chế và hướng phát triển; không điền metric khi chưa chạy.
- Ghi nguồn hai dataset, bài giảng, tài liệu thư viện và tài liệu Attention thực sự đã sử dụng.
- Thư ghép; Trang và Đông đối chiếu nội dung với notebook và bảng output.

## Kiểm tra trước khi nộp

- Phạm vi chỉ có Task 2/Task 3; tên thành viên thống nhất.
- Mọi số liệu khớp output; ghi rõ số mẫu, đơn vị, tập đánh giá.
- Hình Figure 8 đã chọn đặt ở `task3_plate_recognition/outputs/figure8_task3_test_examples.png`.
- Bản PDF báo cáo hoàn chỉnh đặt ở thư mục gốc với tên `Group3_Project2_Report.pdf`; cập nhật số liệu và đường dẫn artifact trước khi nộp. Báo cáo hiện được giữ private bởi `.gitignore`.
- Chạy lại cả hai notebook; mỗi thành viên giải thích được một mẫu thật của cả hai task.
