"""
evaluate.py
===========
Các hàm đánh giá và trực quan hoá độc lập — có thể chạy sau training
mà không cần train lại.

Nội dung:
  - Ma trận nhầm lẫn (Confusion Matrix)
  - t-SNE không gian ẩn (Latent Space Visualisation)
  - Biểu đồ F1 theo từng lớp
  - Phân tích lỗi tái tạo (Reconstruction Error)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CLASS_NAMES, SAVED_MODELS, DATA_PROC_DIR, DEVICE
from models.autoencoder  import load_autoencoder, encode_dataset
from models.classifier   import load_classifier, evaluate_classifier, predict


# ─── Tải mô hình và dữ liệu test từ ổ cứng ──────────────────────────────────
def load_artifacts():
    """
    Tải autoencoder, classifier và dữ liệu test đã lưu.
    Dùng sau khi đã chạy training ít nhất một lần.
    """
    ae  = load_autoencoder(device=DEVICE)
    clf = load_classifier(device=DEVICE)

    # Tải X_test và y_test — luôn đồng bộ với nhau (cùng lần preprocess)
    X_test = np.load(os.path.join(DATA_PROC_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_PROC_DIR, "y_test.npy"))

    # Tính lại Z_test từ X_test thay vì load Z_test.npy có thể stale
    # (Z_test.npy và y_test.npy có thể từ các lần chạy khác nhau)
    Z_test = encode_dataset(ae, X_test)
    return ae, clf, Z_test, y_test


# ─── Vẽ ma trận nhầm lẫn ─────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, class_names: list,
                          save_path: str = None):
    """
    Heatmap của confusion matrix.

    Confusion Matrix (N_class × N_class):
      - Hàng i = nhãn thật sự là lớp i
      - Cột j  = mô hình dự đoán là lớp j
      - cm[i][i] (đường chéo) = dự đoán đúng
      - cm[i][j] (i≠j) = nhầm lẫn: thật là i nhưng đoán là j
    """
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Nhan Du Doan", fontsize=12)
    ax.set_ylabel("Nhan That Su", fontsize=12)
    ax.set_title("Ma Tran Nham Lan - Phat Hien Botnet IoT", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ─── t-SNE không gian ẩn ─────────────────────────────────────────────────────
def plot_tsne(
    Z:         np.ndarray,
    y:         np.ndarray,
    n_samples: int = 3000,
    save_path: str = None,
):
    """
    Trực quan hoá không gian ẩn bằng t-SNE (16D -> 2D).

    t-SNE (t-distributed Stochastic Neighbor Embedding):
      - Thuật toán giảm chiều phi tuyến
      - Bảo toàn cấu trúc cục bộ (local structure) của dữ liệu
      - Các điểm gần nhau trong không gian cao chiều → gần nhau trong 2D
      - Nếu các lớp tách biệt rõ trong 2D → Autoencoder học tốt

    n_samples: giới hạn số điểm để t-SNE chạy không quá chậm
    """
    if len(Z) > n_samples:
        idx = np.random.choice(len(Z), n_samples, replace=False)
        Z, y = Z[idx], y[idx]

    print("[evaluate] Dang chay t-SNE (co the mat ~30 giay)...")
    z2d = TSNE(
        n_components=2,
        random_state=42,
        perplexity=40,
        init="pca",          # khởi tạo bằng PCA cho ổn định hơn
        learning_rate="auto"
    ).fit_transform(Z)

    # Vẽ scatter plot với màu theo lớp
    present = np.unique(y)
    palette = plt.cm.get_cmap("tab20", len(present))

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(present):
        mask = y == cls
        ax.scatter(z2d[mask, 0], z2d[mask, 1],
                   c=[palette(i)], label=CLASS_NAMES[cls],
                   s=8, alpha=0.6)
    ax.legend(markerscale=3, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_title("t-SNE: Khong Gian An Autoencoder (N-BaIoT)")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ─── Biểu đồ F1 theo từng lớp ────────────────────────────────────────────────
def plot_per_class_metrics(report: dict, save_path: str = None):
    """
    Biểu đồ thanh ngang (bar chart) Precision/Recall/F1 theo từng lớp.

    Giúp xác định lớp nào mô hình dự đoán kém nhất (để cải thiện).
    """
    # Lấy các lớp thật sự (bỏ các dòng tổng hợp)
    rows = {
        k: v for k, v in report.items()
        if isinstance(v, dict) and k not in
        {"accuracy", "macro avg", "weighted avg"}
    }
    df = pd.DataFrame(rows).T[["precision", "recall", "f1-score"]]
    ax = df.plot(kind="bar", figsize=(12, 5), colormap="viridis", edgecolor="k")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Diem so")
    ax.set_title("Precision / Recall / F1 Theo Tung Lop")
    ax.legend(loc="lower right")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig = ax.get_figure()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ─── Phân tích lỗi tái tạo ───────────────────────────────────────────────────
def plot_reconstruction_error(
    ae,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = None,
):
    """
    Vẽ phân phối lỗi tái tạo (MSE) của Autoencoder theo từng lớp.

    Ý tưởng:
      - Autoencoder được train chủ yếu trên dữ liệu bình thường
      - Dữ liệu bình thường → lỗi tái tạo THẤP (tái tạo chính xác)
      - Dữ liệu tấn công → lỗi tái tạo CAO (ngoài phân phối đã học)
      - Có thể dùng ngưỡng lỗi để phát hiện bất thường (anomaly detection)
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ae.eval()
    t = torch.tensor(X_test, dtype=torch.float32)
    loader = DataLoader(TensorDataset(t), batch_size=1024, shuffle=False)

    errors = []
    with torch.no_grad():
        for (x,) in loader:
            x_re, _ = ae(x.to(DEVICE))
            # MSE từng mẫu: trung bình sai số bình phương trên 115 chiều
            mse = ((x.to(DEVICE) - x_re) ** 2).mean(dim=1)
            errors.append(mse.cpu().numpy())
    errors = np.concatenate(errors)

    # Histogram phân phối lỗi, tô màu theo lớp
    present = np.unique(y_test)
    fig, ax = plt.subplots(figsize=(10, 5))
    for cls in present:
        mask = y_test == cls
        ax.hist(errors[mask], bins=60, alpha=0.5,
                label=CLASS_NAMES[cls], density=True)
    ax.set_xlabel("Loi Tai Tao (MSE)")
    ax.set_ylabel("Mat do xac suat")
    ax.set_title("Phan Phoi Loi Tai Tao Autoencoder Theo Loai Traffic")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ─── Chạy đánh giá đầy đủ ────────────────────────────────────────────────────
def full_evaluation():
    """
    Tải mô hình đã lưu và chạy toàn bộ đánh giá + sinh biểu đồ.
    Lưu tất cả biểu đồ vào saved_models/plots/.
    """
    ae, clf, Z_test, y_test = load_artifacts()
    results = evaluate_classifier(clf, Z_test, y_test)

    # Tạo thư mục lưu biểu đồ
    plots_dir = os.path.join(SAVED_MODELS, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Vẽ và lưu từng biểu đồ
    plot_confusion_matrix(
        results["cm"], results["class_names"],
        save_path=os.path.join(plots_dir, "confusion_matrix.png"),
    )
    plot_per_class_metrics(
        results["report"],
        save_path=os.path.join(plots_dir, "per_class_metrics.png"),
    )
    plot_tsne(
        Z_test, y_test,
        save_path=os.path.join(plots_dir, "tsne_latent.png"),
    )

    # Tải dữ liệu gốc (115 chiều) để tính lỗi tái tạo
    X_test_raw = np.load(os.path.join(DATA_PROC_DIR, "X_test.npy"))
    plot_reconstruction_error(
        ae, X_test_raw, y_test,
        save_path=os.path.join(plots_dir, "reconstruction_error.png"),
    )
    print(f"\n[evaluate] Da luu tat ca bieu do vao {plots_dir}")
    return results


if __name__ == "__main__":
    full_evaluation()
