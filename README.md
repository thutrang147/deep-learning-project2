# Intelligent Transportation System: Hourly Traffic Volume Forecasting and Automatic License Plate Recognition using Attention-based Deep Learning Models

## Giới thiệu

Project cuối kỳ môn Deep Learning của **Nhóm 3** gồm 3 nhiệm vụ theo đúng yêu cầu đề bài (`Final Project Requirements 2026.pdf`):

- **Task 1 — Dự báo lưu lượng xe tại 1 điểm tương lai ($t+2$):** dùng mạng RNN/LSTM kết hợp cơ chế Attention để dự báo `traffic_volume` cách 2 bước thời gian phía trước.
- **Task 2 — Dự báo lưu lượng xe đa bước liên tiếp ($t+1 \dots t+5$):** dùng mạng Encoder–Decoder (Sequence-to-Sequence) kết hợp Attention để dự báo `traffic_volume` cho 5 giờ liên tiếp tiếp theo.
- **Task 3 — Nhận dạng chuỗi ký tự biển số xe từ ảnh:** dùng CNN Encoder kết hợp RNN/LSTM Decoder và Attention để nhận diện chuỗi chữ cái và chữ số từ ảnh biển số xe.

> 📌 **Quy chuẩn code & hướng dẫn cho các thành viên và AI Assistant:** Xem chi tiết tại [**`PROJECT_GUIDELINES.md`**](PROJECT_GUIDELINES.md).
> 📄 **Cấu trúc Báo cáo Word & Phân công viết báo cáo (A, B, C):** Xem chi tiết tại [**`REPORT_STRUCTURE.md`**](REPORT_STRUCTURE.md).

## Dữ liệu

- **Task 1 & Task 2:** [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) (48,204 dòng theo giờ). Cột mục tiêu là `traffic_volume`. Đặt file CSV tại `data/raw/task2/Metro_Interstate_Traffic_Volume.csv`.
- **Task 3:** [Taiwan License Plate Recognition](https://huggingface.co/datasets/EZCon/taiwan-license-plate-recognition) (2,589 ảnh: 1,812 Train / 518 Validation / 259 Test). Dùng `xywhr` để cắt vùng biển số và `license_number` làm nhãn tại `data/raw/task3/`.

*(Dữ liệu gốc trong `data/raw/` không được theo dõi trong Git theo cấu hình `.gitignore`)*.

## Cấu trúc repo

```text
.
├── PROJECT_GUIDELINES.md               # Quy chuẩn chung cho 3 thành viên & AI Assistant
├── README.md                           # Tổng quan dự án
├── data/raw/                           # Dữ liệu cục bộ (không đưa lên Git)
├── report/                             # Báo cáo cuối kỳ
├── task1_traffic_single_step/          # Task 1 (Người A)
│   └── task1_single_step_forecasting.ipynb
├── task2_traffic_forecasting/          # Task 2 (Người B)
│   └── traffic_forecasting.ipynb
└── task3_plate_recognition/            # Task 3 (Người C)
    └── license_plate_recognition.ipynb
```

## Danh sách Notebooks (Đầu mục chuẩn hóa theo mẫu Báo cáo của Giảng viên)

- [Notebook Task 1 – Dự báo 1 điểm tương lai ($t+2$)](task1_traffic_single_step/task1_single_step_forecasting.ipynb)
- [Notebook Task 2 – Dự báo 5 điểm liên tiếp ($t+1 \dots t+5$)](task2_traffic_forecasting/traffic_forecasting.ipynb)
- [Notebook Task 3 – Nhận dạng chuỗi biển số xe từ ảnh](task3_plate_recognition/license_plate_recognition.ipynb)
