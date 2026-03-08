"""
autoencoder.py  (PyTorch)
=========================
Autoencoder đối xứng để GIẢM CHIỀU dữ liệu.

Ý tưởng cốt lõi:
  - Encoder nén 115 đặc trưng xuống còn 16 (bottleneck / nút cổ chai)
  - Decoder tái tạo lại 115 đặc trưng từ 16 chiều
  - Sau training, chỉ dùng Encoder để trích xuất đặc trưng gọn hơn

Kiến trúc mặc định (N_FEATURES=115, LATENT=16):
  Encoder: 115 -> 64 -> 32 -> 16
  Decoder: 16  -> 32 -> 64 -> 115
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    AE_LATENT_DIM, AE_ENCODER_DIMS, AE_DROPOUT, AE_L2_REG,
    AE_EPOCHS, AE_BATCH_SIZE, AE_LR, SAVED_MODELS, DEVICE, N_FEATURES,
)


# ─── Lớp Encoder ─────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """
    Phần nén của Autoencoder.
    Chuyển đổi: input_dim → hidden_dims → latent_dim

    Mỗi lớp ẩn gồm:
      - Linear: phép biến đổi tuyến tính  y = Wx + b
      - BatchNorm1d: chuẩn hoá theo batch, giúp training ổn định hơn
      - ReLU: hàm kích hoạt phi tuyến  f(x) = max(0, x)
      - Dropout: ngẫu nhiên tắt một số neuron để tránh overfitting
    Lớp cuối (latent) KHÔNG có activation để giữ nguyên giá trị.
    """
    def __init__(
        self,
        input_dim:   int   = N_FEATURES,
        hidden_dims: list  = AE_ENCODER_DIMS,
        latent_dim:  int   = AE_LATENT_DIM,
        dropout:     float = AE_DROPOUT,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            # Mỗi bước: Linear + chuẩn hoá + kích hoạt + regularize
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        # Lớp bottleneck — KHÔNG activation, để giá trị ẩn không bị giới hạn
        layers += [nn.Linear(in_dim, latent_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─── Lớp Decoder ─────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """
    Phần tái tạo của Autoencoder.
    Chuyển đổi: latent_dim → hidden_dims (đảo ngược) → output_dim

    Đây là phép đảo ngược của Encoder.
    Lớp cuối không có activation vì đặc trưng đầu vào đã được chuẩn hoá
    bằng StandardScaler (có thể âm hoặc dương).
    """
    def __init__(
        self,
        latent_dim:  int   = AE_LATENT_DIM,
        hidden_dims: list  = AE_ENCODER_DIMS,  # sẽ được đảo ngược bên dưới
        output_dim:  int   = N_FEATURES,
        dropout:     float = AE_DROPOUT,
    ):
        super().__init__()
        layers = []
        in_dim = latent_dim
        # reversed(hidden_dims): đi theo chiều ngược lại của Encoder
        for h in reversed(hidden_dims):
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        # Lớp đầu ra tái tạo về kích thước ban đầu
        layers += [nn.Linear(in_dim, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


# ─── Autoencoder hoàn chỉnh ──────────────────────────────────────────────────
class Autoencoder(nn.Module):
    """
    Ghép Encoder và Decoder thành một mô hình hoàn chỉnh.

    Trong quá trình training:
      - forward() trả về (x_reconstructed, z_latent)
      - Loss = MSE(x_reconstructed, x_original) → tối thiểu hoá

    Sau training:
      - Chỉ dùng encode() để lấy vector 16 chiều cho classifier
    """
    def __init__(
        self,
        input_dim:   int   = N_FEATURES,
        hidden_dims: list  = AE_ENCODER_DIMS,
        latent_dim:  int   = AE_LATENT_DIM,
        dropout:     float = AE_DROPOUT,
    ):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim, dropout)
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim, dropout)

    def forward(self, x):
        z    = self.encoder(x)   # nén xuống latent space
        x_re = self.decoder(z)   # tái tạo lại từ latent space
        return x_re, z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Chỉ trích xuất latent vector (dùng khi inference, không cần gradient)."""
        self.eval()
        with torch.no_grad():
            return self.encoder(x)


# ─── Lớp huấn luyện Autoencoder ──────────────────────────────────────────────
class AETrainer:
    """
    Quản lý toàn bộ vòng lặp training của Autoencoder.

    Các kỹ thuật được áp dụng:
      - Adam optimizer: tự điều chỉnh learning rate theo từng tham số
      - ReduceLROnPlateau: giảm learning rate khi val_loss không cải thiện
      - Early stopping: dừng sớm nếu val_loss không cải thiện sau N epoch
      - Best checkpoint: lưu lại trạng thái tốt nhất trong quá trình training
    """
    def __init__(
        self,
        model:   Autoencoder,
        lr:      float = AE_LR,
        l2_reg:  float = AE_L2_REG,
        device:  str   = DEVICE,
    ):
        self.model    = model.to(device)
        self.device   = device

        # MSELoss: đo độ khác biệt giữa x_original và x_reconstructed
        self.criterion = nn.MSELoss()

        # Adam: optimizer hiện đại, tự điều chỉnh LR theo gradient history
        # weight_decay = L2 regularization, giúp tránh overfitting
        self.optimizer = optim.Adam(
            model.parameters(), lr=lr, weight_decay=l2_reg
        )

        # Giảm LR xuống 50% nếu val_loss không giảm trong 5 epoch liên tiếp
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5
        )
        # Lưu lịch sử loss để vẽ đồ thị
        self.history = {"train_loss": [], "val_loss": []}

    def _make_loader(self, X: np.ndarray, batch_size: int, shuffle: bool):
        """Tạo DataLoader từ numpy array — PyTorch cần dữ liệu ở dạng Tensor."""
        t = torch.tensor(X, dtype=torch.float32)
        return DataLoader(TensorDataset(t), batch_size=batch_size,
                          shuffle=shuffle, num_workers=0, pin_memory=False)

    def _epoch(self, loader: DataLoader, train: bool) -> float:
        """
        Chạy 1 epoch (lượt qua toàn bộ dữ liệu).
        train=True  → bật gradient, cập nhật trọng số
        train=False → tắt gradient, chỉ tính loss (validation)
        """
        self.model.train(train)
        total_loss = 0.0
        with torch.set_grad_enabled(train):
            for (x,) in loader:
                x = x.to(self.device)
                x_re, _ = self.model(x)             # forward pass
                loss = self.criterion(x_re, x)       # MSE(tái tạo, gốc)
                if train:
                    self.optimizer.zero_grad()       # xoá gradient cũ
                    loss.backward()                  # backward pass
                    self.optimizer.step()            # cập nhật trọng số
                total_loss += loss.item() * len(x)
        return total_loss / len(loader.dataset)

    def fit(
        self,
        X_train:    np.ndarray,
        X_val:      np.ndarray,
        epochs:     int = AE_EPOCHS,
        batch_size: int = AE_BATCH_SIZE,
        early_stop: int = 10,         # dừng nếu không cải thiện trong 10 epoch
    ):
        """Huấn luyện Autoencoder với early stopping và checkpoint tốt nhất."""
        train_loader = self._make_loader(X_train, batch_size, shuffle=True)
        val_loader   = self._make_loader(X_val,   batch_size, shuffle=False)

        best_val    = float("inf")  # giá trị val_loss tốt nhất
        patience_cnt = 0            # đếm số epoch liên tiếp không cải thiện
        best_state   = None         # lưu trạng thái tốt nhất

        for epoch in range(1, epochs + 1):
            tr_loss = self._epoch(train_loader, train=True)
            va_loss = self._epoch(val_loader,   train=False)
            self.scheduler.step(va_loss)   # điều chỉnh learning rate

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(va_loss)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  [AE] Epoch {epoch:03d}/{epochs} | "
                      f"train_loss={tr_loss:.6f} | val_loss={va_loss:.6f}")

            # Kiểm tra xem có cải thiện không
            if va_loss < best_val - 1e-6:
                best_val     = va_loss
                # Lưu bản sao trọng số tốt nhất trên CPU
                best_state   = {k: v.cpu().clone()
                                for k, v in self.model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= early_stop:
                    print(f"  [AE] Early stopping tai epoch {epoch}")
                    break

        # Khôi phục trạng thái tốt nhất
        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"  [AE] Best val_loss = {best_val:.6f}")

    def save(self, path: str = None):
        """Lưu trọng số mô hình xuống file .pt (PyTorch format)."""
        path = path or os.path.join(SAVED_MODELS, "autoencoder.pt")
        torch.save(self.model.state_dict(), path)
        print(f"  [AE] Model saved -> {path}")

    def plot_loss(self, save_path: str = None):
        """Vẽ đồ thị training curve (train loss vs val loss theo epoch)."""
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.history["train_loss"], label="Train Loss")
        ax.plot(self.history["val_loss"],   label="Val Loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
        ax.set_title("Autoencoder Training Curve")
        ax.legend(); ax.grid(True)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig


# ─── Hàm tiện ích cho inference ──────────────────────────────────────────────
def load_autoencoder(path: str = None, device: str = DEVICE) -> Autoencoder:
    """Tải mô hình Autoencoder đã train từ file .pt về bộ nhớ."""
    path = path or os.path.join(SAVED_MODELS, "autoencoder.pt")
    model = Autoencoder()
    # map_location: cho phép tải mô hình train trên GPU sang CPU (hoặc ngược lại)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()   # tắt dropout và BatchNorm ở chế độ inference
    return model


def encode_dataset(
    model:      Autoencoder,
    X:          np.ndarray,
    batch_size: int = 1024,
    device:     str = DEVICE,
) -> np.ndarray:
    """
    Mã hoá toàn bộ tập dữ liệu X thành latent space.
    Xử lý theo batch để không tốn quá nhiều bộ nhớ GPU.
    Trả về numpy array shape (N, latent_dim).
    """
    model.eval()
    t = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(TensorDataset(t), batch_size=batch_size, shuffle=False)
    latents = []
    with torch.no_grad():   # không tính gradient khi inference
        for (x,) in loader:
            z = model.encoder(x.to(device))
            latents.append(z.cpu().numpy())
    return np.vstack(latents).astype(np.float32)
