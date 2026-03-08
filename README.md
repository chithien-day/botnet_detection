# Phát Hiện Botnet IoT bằng Giảm Chiều Deep Learning

> **Đề tài:** Dimensionality Reduction with Deep Learning Classification for Botnet Detection in the Internet of Things
> **Dataset:** N-BaIoT (UCI ML Repository)
> **Framework:** PyTorch
> **Phương pháp:** Autoencoder (giảm chiều) + DNN (phân loại)

---

## Mục Lục

1. [Giới thiệu bài toán](#1-giới-thiệu-bài-toán)
2. [Dataset N-BaIoT](#2-dataset-n-baiot)
3. [Kiến trúc mô hình](#3-kiến-trúc-mô-hình)
4. [Cấu trúc thư mục](#4-cấu-trúc-thư-mục)
5. [Cài đặt môi trường](#5-cài-đặt-môi-trường)
6. [Cách chạy](#6-cách-chạy)
7. [Kết quả](#7-kết-quả)
8. [Dashboard](#8-dashboard)
9. [Giải thích từng module](#9-giải-thích-từng-module)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

---

## 1. Giới Thiệu Bài Toán

### Vấn đề
Các thiết bị IoT (camera, router, chuông cửa thông minh...) thường có bảo mật yếu và trở thành mục tiêu của **botnet** — mạng thiết bị bị nhiễm mã độc để thực hiện tấn công DDoS quy mô lớn.

**Mirai botnet (2016)** là ví dụ điển hình: lây nhiễm hơn 600,000 thiết bị IoT và thực hiện cuộc tấn công DDoS lớn nhất lịch sử (620 Gbps), làm sập Twitter, Reddit, GitHub.

### Thách thức
- Dữ liệu lưu lượng mạng có **115 đặc trưng** — quá nhiều chiều (curse of dimensionality)
- Cần phân biệt **11 loại traffic** (1 bình thường + 10 loại tấn công)
- Cần phát hiện **theo thời gian thực**

### Giải pháp đề xuất
```
Giảm chiều (115→16) bằng Autoencoder  →  Phân loại (11 lớp) bằng DNN
```

Ưu điểm:
- Autoencoder loại bỏ nhiễu, giữ lại thông tin quan trọng nhất
- DNN học trên không gian 16 chiều → đơn giản hơn, nhanh hơn
- Kết hợp giảm chiều + phân loại trong một pipeline end-to-end

---

## 2. Dataset N-BaIoT

| Thông tin | Chi tiết |
|-----------|----------|
| **Tên đầy đủ** | Network-Based Anomaly Detection of IoT Botnet Attacks |
| **Nguồn** | UCI ML Repository |
| **Tác giả** | Meidan et al. (2018), Đại học Ben-Gurion |
| **Số thiết bị** | 9 thiết bị IoT thương mại |
| **Số đặc trưng** | 115 đặc trưng thống kê |
| **Số lớp** | 11 (1 bình thường + 10 tấn công) |
| **Kích thước** | ~1 GB |

### 115 Đặc Trưng

Dữ liệu được trích xuất từ **stream gói tin mạng** theo 4 nhóm thống kê:

| Nhóm | Mô tả | Cửa sổ thời gian |
|------|-------|------------------|
| **H** | Thống kê theo IP nguồn | 100ms, 500ms, 1.5s, 10s, 60s |
| **HH** | Thống kê theo cặp IP nguồn–đích | 100ms, 500ms, 1.5s, 10s, 60s |
| **HpHp** | Thống kê theo cặp cổng nguồn–đích | 100ms, 500ms, 1.5s, 10s, 60s |
| **HH_jit** | Jitter (biến thiên độ trễ) | 100ms, 500ms, 1.5s, 10s, 60s |

Với mỗi cửa sổ: **trọng số, trung bình, độ lệch chuẩn, bán kính, độ lớn, hiệp phương sai, tương quan**

### 11 Lớp Traffic

| Mã | Lớp | Loại | Mô tả |
|----|-----|------|-------|
| 0 | benign | Bình thường | Traffic IoT bình thường |
| 1 | gafgyt_combo | BASHLITE | Kết hợp nhiều kiểu tấn công |
| 2 | gafgyt_junk | BASHLITE | Gửi gói tin rác |
| 3 | gafgyt_scan | BASHLITE | Quét cổng mở |
| 4 | gafgyt_tcp | BASHLITE | TCP flood |
| 5 | gafgyt_udp | BASHLITE | UDP flood |
| 6 | mirai_ack | Mirai | ACK flood |
| 7 | mirai_scan | Mirai | Quét cổng |
| 8 | mirai_syn | Mirai | SYN flood |
| 9 | mirai_udp | Mirai | UDP flood |
| 10 | mirai_udpplain | Mirai | UDP không có payload |

---

## 3. Kiến Trúc Mô Hình

### Tổng quan pipeline

```
Dữ liệu mạng IoT thô
        │
        ▼
StandardScaler (chuẩn hoá)
        │
        ▼
┌─────────────────────────────────────────┐
│           AUTOENCODER                   │
│                                         │
│  Encoder:  115 → 64 → 32 → [16]        │
│                               │         │
│  Decoder:  [16] → 32 → 64 → 115        │
│                               │         │
│  Loss: MSELoss (tái tạo lại) │         │
└───────────────────────────────┼─────────┘
                                │ latent (16 chiều)
                                ▼
┌─────────────────────────────────────────┐
│           DNN CLASSIFIER                │
│                                         │
│  16 → 128 → 64 → 32 → 11 lớp          │
│  Loss: CrossEntropyLoss                 │
└─────────────────────────────────────────┘
        │
        ▼
Dự đoán: benign / gafgyt_xxx / mirai_xxx
```

### Chi tiết Autoencoder

```python
Encoder(
  Linear(115, 64) → BatchNorm1d(64) → ReLU → Dropout(0.2)
  Linear(64,  32) → BatchNorm1d(32) → ReLU → Dropout(0.2)
  Linear(32,  16)   ← bottleneck (không activation)
)
Decoder(
  Linear(16,  32) → BatchNorm1d(32) → ReLU → Dropout(0.2)
  Linear(32,  64) → BatchNorm1d(64) → ReLU → Dropout(0.2)
  Linear(64, 115)   ← tái tạo đầu vào
)
Optimizer : Adam (lr=1e-3, weight_decay=1e-4)
Scheduler : ReduceLROnPlateau (patience=5, factor=0.5)
Loss      : MSELoss
```

### Chi tiết DNN Classifier

```python
DNNClassifier(
  Linear(16,  128) → BatchNorm1d(128) → ReLU → Dropout(0.3)
  Linear(128,  64) → BatchNorm1d(64)  → ReLU → Dropout(0.3)
  Linear(64,   32) → BatchNorm1d(32)  → ReLU → Dropout(0.3)
  Linear(32,   11)   ← logits (11 lớp)
)
Optimizer : Adam (lr=1e-3, weight_decay=1e-4)
Scheduler : CosineAnnealingLR (T_max=60, eta_min=1e-5)
Loss      : CrossEntropyLoss
```

### Kỹ thuật chống Overfitting
- **Dropout**: tắt ngẫu nhiên neuron trong training
- **BatchNorm**: chuẩn hoá giữa các lớp, ổn định gradient
- **L2 Regularization** (weight_decay): phạt trọng số lớn
- **Early Stopping**: dừng khi val_loss/val_acc không cải thiện
- **Learning Rate Scheduling**: giảm LR tự động

---

## 4. Cấu Trúc Thư Mục

```
botnet_detection/
│
├── config.py                    ← Cấu hình trung tâm (hyperparams, paths)
├── main.py                      ← Entry point — chạy từ đây
├── requirements.txt             ← Danh sách thư viện cần cài
├── README.md                    ← File này
│
├── src/                         ← Mã nguồn chính
│   ├── data_loader.py           ← Tải/tạo dataset N-BaIoT
│   ├── preprocessing.py         ← Làm sạch, chuẩn hoá, phân chia
│   ├── train.py                 ← Pipeline training end-to-end
│   └── evaluate.py              ← Đánh giá và vẽ biểu đồ
│
├── models/                      ← Định nghĩa mô hình PyTorch
│   ├── autoencoder.py           ← Autoencoder (Encoder + Decoder)
│   └── classifier.py            ← DNN Classifier
│
├── dashboard/
│   └── app.py                   ← Streamlit Dashboard (5 trang)
│
├── notebooks/
│   └── botnet_detection.ipynb   ← Jupyter Notebook đầy đủ
│
├── data/
│   ├── raw/                     ← Dataset N-BaIoT thô (CSV)
│   └── processed/               ← Dữ liệu đã xử lý (.npy)
│
└── saved_models/                ← Mô hình và kết quả đã lưu
    ├── autoencoder.pt           ← Trọng số Autoencoder
    ├── classifier.pt            ← Trọng số Classifier
    ├── scaler.pkl               ← StandardScaler đã fit
    ├── results.json             ← Tóm tắt kết quả
    ├── ae_loss.png              ← Đồ thị training AE
    ├── clf_curves.png           ← Đồ thị training Classifier
    └── plots/
        ├── confusion_matrix.png
        ├── per_class_metrics.png
        ├── tsne_latent.png
        └── reconstruction_error.png
```

---

## 5. Cài Đặt Môi Trường

### Yêu cầu
- Python 3.9+
- CUDA (tuỳ chọn, có GPU sẽ nhanh hơn)

### Cài thư viện

```bash
pip install -r requirements.txt
```

Hoặc cài thủ công:

```bash
pip install torch scikit-learn pandas numpy matplotlib seaborn
pip install streamlit plotly tqdm joblib imbalanced-learn umap-learn
```

### Kiểm tra CUDA

```python
import torch
print(torch.cuda.is_available())  # True nếu có GPU
print(torch.cuda.get_device_name(0))  # Tên GPU
```

---

## 6. Cách Chạy

### Cách 1: Dữ liệu giả (nhanh, không cần tải về)

```bash
cd botnet_detection
python main.py --synthetic
```

Tuỳ chỉnh số mẫu:
```bash
python main.py --synthetic --n-synthetic 5000
```

### Cách 2: Dataset thật N-BaIoT (~1 GB)

```bash
python main.py --download
```

### Cách 3: Đã có dataset thật trên ổ cứng

Giải nén vào `data/raw/N-BaIoT/` rồi chạy:
```bash
python main.py
```

### Tuỳ chỉnh số epoch

```bash
python main.py --synthetic --ae-epochs 100 --clf-epochs 120
```

### Chỉ chạy đánh giá (đã có mô hình)

```bash
python main.py --eval-only
```

### Mở Dashboard

```bash
streamlit run dashboard/app.py
```

### Mở Jupyter Notebook

```bash
cd notebooks
jupyter notebook botnet_detection.ipynb
```

---

## 7. Kết Quả

### Với dữ liệu giả (synthetic, 2000 mẫu/lớp, 50 epoch AE + 60 epoch CLF)

| Chỉ số | Giá trị |
|--------|---------|
| **Accuracy** | ~95–99% |
| **Macro F1** | ~95–99% |
| **Chiều gốc** | 115 |
| **Chiều sau giảm** | 16 |
| **Tỉ lệ nén** | 7.2× |

### Với dataset N-BaIoT thật (theo paper gốc)

| Chỉ số | Giá trị |
|--------|---------|
| **Accuracy** | >99% |
| **False Positive Rate** | <0.1% |

### Các biểu đồ tạo ra sau training

| File | Nội dung |
|------|----------|
| `ae_loss.png` | Training curve của Autoencoder |
| `clf_curves.png` | Loss và Accuracy của Classifier |
| `confusion_matrix.png` | Ma trận nhầm lẫn trên tập test |
| `per_class_metrics.png` | F1 theo từng lớp |
| `tsne_latent.png` | t-SNE của không gian ẩn 16 chiều |
| `reconstruction_error.png` | Phân phối lỗi tái tạo |

---

## 8. Dashboard

Streamlit dashboard gồm **5 trang**:

| Trang | Nội dung |
|-------|----------|
| **📊 Tổng Quan** | Chỉ số tổng hợp, kiến trúc mô hình, phân phối dữ liệu |
| **🔍 Không Gian Ẩn** | t-SNE của latent space, histogram từng chiều ẩn |
| **📈 Hiệu Suất** | Confusion matrix, Precision/Recall/F1 từng lớp |
| **🔮 Dự Đoán** | Upload CSV hoặc nhập tay để phân loại traffic |
| **📂 Dataset** | Thông tin N-BaIoT, 11 lớp, 9 thiết bị |

```bash
streamlit run dashboard/app.py
# Mở trình duyệt: http://localhost:8501
```

---

## 9. Giải Thích Từng Module

### `config.py`
Nơi tập trung **tất cả** hyperparameter và đường dẫn. Khi cần thay đổi
cấu hình (ví dụ tăng latent_dim từ 16 lên 32), chỉ sửa ở đây.

### `src/data_loader.py`
- `generate_synthetic_nbaiot()`: tạo dữ liệu giả để kiểm thử nhanh
- `download_nbaiot()`: tải dataset thật từ UCI
- `get_dataset()`: hàm thống nhất để lấy dataset

### `src/preprocessing.py`
- `clean()`: xử lý NaN, Inf, giá trị âm
- `split()`: phân chia stratified (giữ tỉ lệ lớp)
- `fit_scaler()` + `apply_scaler()`: chuẩn hoá StandardScaler
- `preprocess()`: pipeline đầy đủ, lưu file .npy

### `models/autoencoder.py`
- `Encoder`: nén 115 → 16 chiều
- `Decoder`: tái tạo 16 → 115 chiều
- `Autoencoder`: ghép Encoder + Decoder
- `AETrainer`: vòng lặp training với early stopping
- `encode_dataset()`: mã hoá toàn bộ dataset sang latent space

### `models/classifier.py`
- `DNNClassifier`: mạng 4 lớp (16→128→64→32→11)
- `ClassifierTrainer`: training với CosineAnnealingLR + early stopping
- `predict()`: dự đoán nhãn và xác suất
- `evaluate_classifier()`: accuracy + classification report + confusion matrix

### `src/train.py`
Pipeline end-to-end:
1. Tải dữ liệu → Tiền xử lý → Train AE → Encode → Train CLF → Evaluate

### `src/evaluate.py`
- Confusion matrix heatmap
- t-SNE latent space
- Per-class F1 bar chart
- Reconstruction error histogram

### `dashboard/app.py`
Streamlit dashboard 5 trang, kết nối với mô hình đã lưu để:
- Hiển thị kết quả đánh giá tương tác
- Dự đoán traffic mới theo thời gian thực

---

## 10. Tài Liệu Tham Khảo

1. **Meidan, Y., et al. (2018)**. N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep Autoencoders. *IEEE Pervasive Computing*, 17(3), 12-22.

2. **Hinton, G. E., & Salakhutdinov, R. R. (2006)**. Reducing the Dimensionality of Data with Neural Networks. *Science*, 313(5786), 504-507.

3. **Diro, A. A., & Chilamkurti, N. (2018)**. Distributed attack detection scheme using deep learning approach for Internet of Things. *Future Generation Computer Systems*, 82, 761-768.

4. **Mirsky, Y., et al. (2018)**. Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection. *NDSS Symposium*.

5. **UCI ML Repository — N-BaIoT Dataset**:
   https://archive.ics.uci.edu/ml/datasets/detection_of_IoT_botnet_attacks_N_BaIoT

---

## Thông Tin Kỹ Thuật

| Thành phần | Phiên bản |
|------------|-----------|
| Python | 3.9+ |
| PyTorch | ≥ 2.0.0 |
| scikit-learn | ≥ 1.2.0 |
| Streamlit | ≥ 1.20.0 |
| Plotly | ≥ 5.13.0 |
