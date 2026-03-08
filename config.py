"""
config.py — Cấu hình trung tâm của toàn bộ dự án
==================================================
Tất cả hyperparameter, đường dẫn và hằng số đều nằm ở đây.
Khi cần thay đổi tham số (số epoch, kích thước latent...) chỉ cần
sửa file này, không cần đổi ở nhiều chỗ.
"""
import os

# ─── Đường dẫn thư mục ───────────────────────────────────────────────────────
# os.path.abspath(__file__) = đường dẫn tuyệt đối của file config.py
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))

# Thư mục chứa dữ liệu thô (chưa xử lý) — N-BaIoT CSV gốc
DATA_RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")

# Thư mục chứa dữ liệu đã xử lý — các file .npy (numpy binary)
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")

# Thư mục lưu mô hình đã train — autoencoder.pt, classifier.pt, scaler.pkl
SAVED_MODELS  = os.path.join(BASE_DIR, "saved_models")

# Tự động tạo các thư mục nếu chưa có
for d in [DATA_RAW_DIR, DATA_PROC_DIR, SAVED_MODELS]:
    os.makedirs(d, exist_ok=True)


# ─── Thông tin Dataset N-BaIoT ───────────────────────────────────────────────
# N-BaIoT có 115 đặc trưng thống kê được trích xuất từ lưu lượng mạng:
#   - Nhóm H    : thống kê theo IP nguồn (trong các cửa sổ thời gian)
#   - Nhóm HH   : thống kê theo cặp IP nguồn–đích
#   - Nhóm HpHp : thống kê theo cặp cổng nguồn–đích
#   - HH_jit    : jitter (biến thiên độ trễ) giữa các gói tin
N_FEATURES = 115

# 9 thiết bị IoT thực tế được thu thập dữ liệu
DEVICE_NAMES = [
    "Danmini_Doorbell",
    "Ecobee_Thermostat",
    "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor",
    "Provision_PT737E_Security_Camera",
    "Provision_PT838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera",
]

# 11 lớp traffic: 1 lớp bình thường + 5 Mirai + 5 BASHLITE
# Giá trị (0–10) là mã nhãn số nguyên dùng trong training
ATTACK_TYPES = {
    "benign":         0,   # traffic bình thường
    "gafgyt_combo":   1,   # BASHLITE: kết hợp nhiều kiểu
    "gafgyt_junk":    2,   # BASHLITE: gói tin rác
    "gafgyt_scan":    3,   # BASHLITE: quét cổng
    "gafgyt_tcp":     4,   # BASHLITE: TCP flood
    "gafgyt_udp":     5,   # BASHLITE: UDP flood
    "mirai_ack":      6,   # Mirai: ACK flood
    "mirai_scan":     7,   # Mirai: quét cổng
    "mirai_syn":      8,   # Mirai: SYN flood
    "mirai_udp":      9,   # Mirai: UDP flood
    "mirai_udpplain": 10,  # Mirai: UDP không có payload
}
NUM_CLASSES = len(ATTACK_TYPES)          # = 11
CLASS_NAMES = list(ATTACK_TYPES.keys()) # dùng để in nhãn ra màn hình


# ─── Hyperparameter Autoencoder ───────────────────────────────────────────────
# Autoencoder được dùng để GIẢM CHIỀU: 115 → 16
# Encoder: 115 → 64 → 32 → 16  (nén dần)
# Decoder: 16  → 32 → 64 → 115 (tái tạo lại)

AE_LATENT_DIM   = 16         # số chiều của không gian ẩn (bottleneck)
AE_ENCODER_DIMS = [64, 32]   # kích thước các lớp ẩn của encoder
AE_DROPOUT      = 0.2        # xác suất dropout (tránh overfitting)
AE_L2_REG       = 1e-4       # hệ số regularization L2 (weight decay)
AE_EPOCHS       = 50         # số vòng lặp training
AE_BATCH_SIZE   = 512        # số mẫu xử lý mỗi lần (mini-batch)
AE_LR           = 1e-3       # tốc độ học (learning rate) cho Adam


# ─── Hyperparameter DNN Classifier ───────────────────────────────────────────
# DNN nhận đầu vào là vector 16 chiều từ Encoder, phân loại thành 11 lớp

CLF_HIDDEN_DIMS = [128, 64, 32]  # kích thước các lớp ẩn
CLF_DROPOUT     = 0.3            # dropout cao hơn AE vì bài toán phân loại
CLF_L2_REG      = 1e-4           # regularization L2
CLF_EPOCHS      = 60             # số epoch training
CLF_BATCH_SIZE  = 512            # batch size
CLF_LR          = 1e-3           # learning rate


# ─── Phân chia tập dữ liệu ───────────────────────────────────────────────────
# Tổng: 100% → Train: 70%, Val: 10%, Test: 20%
# stratify=True đảm bảo tỉ lệ lớp đồng đều ở mỗi tập
TEST_SIZE   = 0.20   # 20% dành cho tập test
VAL_SIZE    = 0.10   # 10% dành cho tập validation (từ tổng ban đầu)
RANDOM_SEED = 42     # seed cố định để tái lập kết quả


# ─── Thiết bị tính toán ──────────────────────────────────────────────────────
# Tự động dùng GPU (CUDA) nếu có, không thì dùng CPU
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
