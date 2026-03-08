"""
classifier.py  (PyTorch)
========================
DNN Classifier — phân loại loại traffic dựa trên latent space.

Đầu vào là vector 16 chiều từ Encoder của Autoencoder (không phải 115 chiều
gốc), giúp mô hình học trên không gian đặc trưng đã được nén và làm sạch.

Kiến trúc mặc định (LATENT=16, 11 lớp):
  16 -> 128 -> 64 -> 32 -> 11 (softmax)
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    AE_LATENT_DIM, CLF_HIDDEN_DIMS, CLF_DROPOUT, CLF_L2_REG,
    CLF_EPOCHS, CLF_BATCH_SIZE, CLF_LR,
    NUM_CLASSES, CLASS_NAMES, SAVED_MODELS, DEVICE,
)


# ─── Kiến trúc DNN ───────────────────────────────────────────────────────────
class DNNClassifier(nn.Module):
    """
    Mạng nơ-ron sâu để phân loại 11 lớp traffic.

    Mỗi lớp ẩn gồm: Linear → BatchNorm → ReLU → Dropout
    Lớp đầu ra: Linear → logits (chưa qua softmax)
    → CrossEntropyLoss tự động áp dụng softmax khi tính loss.
    """
    def __init__(
        self,
        input_dim:   int   = AE_LATENT_DIM,    # 16 chiều từ encoder
        hidden_dims: list  = CLF_HIDDEN_DIMS,   # [128, 64, 32]
        num_classes: int   = NUM_CLASSES,        # 11 lớp
        dropout:     float = CLF_DROPOUT,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),    # phép biến đổi tuyến tính
                nn.BatchNorm1d(h),       # chuẩn hoá batch
                nn.ReLU(),               # kích hoạt phi tuyến
                nn.Dropout(dropout),     # regularization
            ]
            in_dim = h
        # Lớp đầu ra: trả về logits (giá trị thô), KHÔNG có softmax
        # vì CrossEntropyLoss đã tích hợp sẵn log_softmax
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        """z: vector latent 16 chiều, trả về logits 11 chiều."""
        return self.net(z)


# ─── Lớp huấn luyện Classifier ───────────────────────────────────────────────
class ClassifierTrainer:
    """
    Quản lý vòng lặp training của DNN Classifier.

    Kỹ thuật sử dụng:
      - CrossEntropyLoss: hàm mất mát cho phân loại đa lớp
      - Adam + CosineAnnealingLR: giảm LR theo hàm cosine (mượt mà hơn)
      - Early stopping: dừng khi val_accuracy không tăng
      - Best checkpoint: lưu lại epoch tốt nhất
    """
    def __init__(
        self,
        model:   DNNClassifier,
        lr:      float = CLF_LR,
        l2_reg:  float = CLF_L2_REG,
        device:  str   = DEVICE,
    ):
        self.model    = model.to(device)
        self.device   = device

        # CrossEntropyLoss = log_softmax + NLLLoss
        # Phù hợp cho bài toán phân loại nhiều lớp
        self.criterion = nn.CrossEntropyLoss()

        # Adam tự điều chỉnh learning rate theo gradient momentum
        self.optimizer = optim.Adam(
            model.parameters(), lr=lr, weight_decay=l2_reg
        )

        # CosineAnnealingLR: LR giảm theo đường cosine từ lr xuống eta_min
        # Tốt hơn StepLR vì giảm mượt hơn, không bị ngắt đột ngột
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=CLF_EPOCHS, eta_min=1e-5
        )

        # Lưu lịch sử để vẽ training curve
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
        }

    def _make_loader(
        self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool
    ):
        """Tạo DataLoader cho cả X (features) và y (labels)."""
        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)   # nhãn phải là kiểu long (int64)
        return DataLoader(
            TensorDataset(xt, yt), batch_size=batch_size,
            shuffle=shuffle, num_workers=0, pin_memory=False,
        )

    def _epoch(self, loader: DataLoader, train: bool):
        """
        1 epoch training hoặc validation.
        Trả về (average_loss, accuracy).
        """
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)           # forward pass
                loss   = self.criterion(logits, y)  # tính loss
                if train:
                    self.optimizer.zero_grad()   # xoá gradient cũ
                    loss.backward()              # backward pass
                    self.optimizer.step()        # cập nhật trọng số
                total_loss += loss.item() * len(x)
                # argmax lấy chỉ số lớp có xác suất cao nhất
                correct    += (logits.argmax(1) == y).sum().item()
                total      += len(x)
        return total_loss / total, correct / total

    def fit(
        self,
        Z_train:    np.ndarray,  # latent vectors của tập train
        y_train:    np.ndarray,  # nhãn tập train
        Z_val:      np.ndarray,  # latent vectors của tập validation
        y_val:      np.ndarray,  # nhãn tập validation
        epochs:     int = CLF_EPOCHS,
        batch_size: int = CLF_BATCH_SIZE,
        early_stop: int = 10,    # dừng nếu val_acc không tăng trong 10 epoch
    ):
        """Huấn luyện DNN với early stopping theo val_accuracy."""
        tr_loader  = self._make_loader(Z_train, y_train, batch_size, True)
        val_loader = self._make_loader(Z_val,   y_val,   batch_size, False)

        best_val_acc = 0.0     # accuracy tốt nhất trên validation set
        patience_cnt = 0       # đếm số epoch không cải thiện
        best_state   = None    # checkpoint tốt nhất

        for epoch in range(1, epochs + 1):
            tr_loss,  tr_acc  = self._epoch(tr_loader,  train=True)
            val_loss, val_acc = self._epoch(val_loader, train=False)
            self.scheduler.step()   # cập nhật learning rate theo cosine

            # Ghi lịch sử
            for k, v in zip(
                ["train_loss", "val_loss", "train_acc", "val_acc"],
                [tr_loss, val_loss, tr_acc, val_acc]
            ):
                self.history[k].append(v)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  [CLF] Epoch {epoch:03d}/{epochs} | "
                      f"loss={tr_loss:.4f}/{val_loss:.4f} | "
                      f"acc={tr_acc:.4f}/{val_acc:.4f}")

            # Kiểm tra cải thiện
            if val_acc > best_val_acc + 1e-4:
                best_val_acc = val_acc
                best_state   = {k: v.cpu().clone()
                                for k, v in self.model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= early_stop:
                    print(f"  [CLF] Early stopping tai epoch {epoch}")
                    break

        # Khôi phục trạng thái tốt nhất
        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"  [CLF] Best val_acc = {best_val_acc:.4f}")

    def save(self, path: str = None):
        """Lưu trọng số classifier xuống file .pt."""
        path = path or os.path.join(SAVED_MODELS, "classifier.pt")
        torch.save(self.model.state_dict(), path)
        print(f"  [CLF] Model saved -> {path}")

    def plot_curves(self, save_path: str = None):
        """Vẽ 2 đồ thị: Loss và Accuracy theo epoch (train vs val)."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(self.history["train_loss"], label="Train")
        ax1.plot(self.history["val_loss"],   label="Val")
        ax1.set_title("Loss Curve"); ax1.legend(); ax1.grid(True)
        ax2.plot(self.history["train_acc"], label="Train")
        ax2.plot(self.history["val_acc"],   label="Val")
        ax2.set_title("Accuracy Curve"); ax2.legend(); ax2.grid(True)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig


# ─── Hàm tiện ích cho inference ──────────────────────────────────────────────
def load_classifier(
    path: str = None, device: str = DEVICE
) -> DNNClassifier:
    """Tải DNN Classifier đã train từ file .pt."""
    path  = path or os.path.join(SAVED_MODELS, "classifier.pt")
    model = DNNClassifier()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(
    model:      DNNClassifier,
    Z:          np.ndarray,     # latent vectors cần dự đoán
    batch_size: int = 1024,
    device:     str = DEVICE,
) -> tuple:
    """
    Dự đoán nhãn và xác suất cho tập dữ liệu Z.

    Trả về:
      - predicted_ids : numpy array (N,) — chỉ số lớp được chọn
      - probabilities : numpy array (N, 11) — xác suất từng lớp
    """
    model.eval()
    t = torch.tensor(Z, dtype=torch.float32)
    loader = DataLoader(TensorDataset(t), batch_size=batch_size, shuffle=False)
    preds, probs = [], []
    with torch.no_grad():
        for (x,) in loader:
            logits = model(x.to(device))
            # softmax chuyển logits thành xác suất (tổng = 1)
            prob   = torch.softmax(logits, dim=1)
            probs.append(prob.cpu().numpy())
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds), np.vstack(probs)


def evaluate_classifier(
    model:  DNNClassifier,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    device: str = DEVICE,
) -> dict:
    """
    Đánh giá đầy đủ mô hình trên tập test.
    Trả về dict chứa: accuracy, classification_report, confusion_matrix, ...
    """
    y_pred, y_prob = predict(model, Z_test, device=device)
    acc = (y_pred == y_test).mean()

    # Chỉ lấy các lớp thực sự có trong y_test (tránh lỗi nếu thiếu lớp)
    present = np.unique(y_test).tolist()
    names   = [CLASS_NAMES[i] for i in present]

    # classification_report: in Precision, Recall, F1 từng lớp
    report = classification_report(
        y_test, y_pred, labels=present, target_names=names, output_dict=True
    )
    # confusion_matrix: ma trận nhầm lẫn
    cm = confusion_matrix(y_test, y_pred, labels=present)

    print(f"\n  [EVAL] Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, labels=present,
                                 target_names=names))
    return {
        "accuracy":    acc,
        "report":      report,    # dict chứa Precision/Recall/F1 từng lớp
        "cm":          cm,        # numpy array (N_class × N_class)
        "y_pred":      y_pred,    # nhãn dự đoán
        "y_prob":      y_prob,    # xác suất dự đoán
        "class_names": names,     # tên lớp (chỉ những lớp có mặt)
    }
