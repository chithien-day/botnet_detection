"""
train.py
========
Pipeline training đầu cuối (end-to-end):
  1. Tải / tạo dataset
  2. Tiền xử lý (làm sạch, chuẩn hoá, phân chia)
  3. Train Autoencoder -> mã hoá sang latent space
  4. Mã hoá tất cả các tập bằng Encoder đã train
  5. Train DNN Classifier trên latent space
  6. Đánh giá và lưu toàn bộ kết quả
"""
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    AE_EPOCHS, AE_BATCH_SIZE, CLF_EPOCHS, CLF_BATCH_SIZE,
    SAVED_MODELS, DATA_PROC_DIR, DEVICE,
)
from src.data_loader   import get_dataset
from src.preprocessing import preprocess, load_processed
from models.autoencoder  import Autoencoder, AETrainer, encode_dataset
from models.classifier   import DNNClassifier, ClassifierTrainer, evaluate_classifier


def run(
    use_synthetic:   bool = False,
    n_synthetic:     int  = 2000,
    download:        bool = False,
    ae_epochs:       int  = AE_EPOCHS,
    clf_epochs:      int  = CLF_EPOCHS,
    skip_preprocess: bool = False,
):
    """
    Hàm chính chạy toàn bộ pipeline training.

    Tham số:
      use_synthetic   : dùng dữ liệu giả (không cần tải về)
      n_synthetic     : số mẫu mỗi lớp trong dữ liệu giả
      download        : tải dataset thật từ UCI
      ae_epochs       : số epoch train Autoencoder
      clf_epochs      : số epoch train Classifier
      skip_preprocess : bỏ qua bước tiền xử lý (dùng file .npy đã có)
    """
    print(f"\n{'='*60}")
    print(" N-BaIoT Botnet Detection - Training Pipeline")
    print(f" Device: {DEVICE}")
    print(f"{'='*60}\n")

    # ── Bước 1: Tải dữ liệu ──────────────────────────────────────────────────
    if skip_preprocess:
        # Tải lại file .npy đã xử lý từ lần chạy trước (tiết kiệm thời gian)
        print("[train] Tai du lieu da xu ly tu o cung...")
        X_train, X_val, X_test, y_train, y_val, y_test, _ = load_processed()
    else:
        # Tải dữ liệu mới và chạy toàn bộ pipeline tiền xử lý
        df = get_dataset(
            use_synthetic=use_synthetic,
            download=download,
            n_synthetic=n_synthetic,
        )
        X_train, X_val, X_test, y_train, y_val, y_test, _, _ = preprocess(df)

    print(f"\n[train] Shapes -> X_train={X_train.shape}, "
          f"X_val={X_val.shape}, X_test={X_test.shape}\n")

    # ── Bước 2: Train Autoencoder (giảm chiều) ────────────────────────────────
    # Giai đoạn 1: học cách nén 115 đặc trưng xuống 16 chiều
    print("-" * 40)
    print("[train] Phase 1 - Autoencoder (Giam chieu)")
    print("-" * 40)
    ae_model   = Autoencoder()
    ae_trainer = AETrainer(ae_model)
    ae_trainer.fit(
        X_train, X_val,
        epochs=ae_epochs,
        batch_size=AE_BATCH_SIZE,
    )
    ae_trainer.save()   # lưu saved_models/autoencoder.pt
    ae_trainer.plot_loss(
        save_path=os.path.join(SAVED_MODELS, "ae_loss.png")
    )

    # ── Bước 3: Mã hoá tất cả tập sang latent space ───────────────────────────
    # Dùng Encoder đã train để chuyển đổi 115 chiều -> 16 chiều
    print("\n[train] Ma hoa cac tap sang latent space...")
    Z_train = encode_dataset(ae_model, X_train)
    Z_val   = encode_dataset(ae_model, X_val)
    Z_test  = encode_dataset(ae_model, X_test)

    # Lưu latent vectors để dùng lại hoặc phân tích sau
    np.save(os.path.join(DATA_PROC_DIR, "Z_train.npy"), Z_train)
    np.save(os.path.join(DATA_PROC_DIR, "Z_val.npy"),   Z_val)
    np.save(os.path.join(DATA_PROC_DIR, "Z_test.npy"),  Z_test)

    print(f"  Latent shape: {Z_train.shape}  "
          f"(giam tu {X_train.shape[1]} -> {Z_train.shape[1]} chieu)")

    # ── Bước 4: Train DNN Classifier (phân loại) ─────────────────────────────
    # Giai đoạn 2: học phân loại 11 lớp từ latent space 16 chiều
    print("\n" + "-" * 40)
    print("[train] Phase 2 - DNN Classifier (tren latent space)")
    print("-" * 40)
    clf_model   = DNNClassifier(input_dim=Z_train.shape[1])
    clf_trainer = ClassifierTrainer(clf_model)
    clf_trainer.fit(
        Z_train, y_train,
        Z_val,   y_val,
        epochs=clf_epochs,
        batch_size=CLF_BATCH_SIZE,
    )
    clf_trainer.save()   # lưu saved_models/classifier.pt
    clf_trainer.plot_curves(
        save_path=os.path.join(SAVED_MODELS, "clf_curves.png")
    )

    # ── Bước 5: Đánh giá trên tập test ───────────────────────────────────────
    print("\n" + "-" * 40)
    print("[train] Danh gia tren tap test")
    print("-" * 40)
    results = evaluate_classifier(clf_model, Z_test, y_test)

    # Lưu tóm tắt kết quả dưới dạng JSON (dùng bởi dashboard)
    import json
    summary = {
        "accuracy":          float(results["accuracy"]),
        "macro_f1":          float(results["report"]["macro avg"]["f1-score"]),
        "weighted_f1":       float(results["report"]["weighted avg"]["f1-score"]),
        "latent_dim":        int(Z_train.shape[1]),
        "original_dim":      int(X_train.shape[1]),
        "compression_ratio": round(X_train.shape[1] / Z_train.shape[1], 1),
    }
    with open(os.path.join(SAVED_MODELS, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[train] Tom tat: {summary}")
    print("\n[train] Training hoan tat!")
    return results


# ─── Giao diện dòng lệnh (CLI) ───────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train botnet detection model")
    parser.add_argument("--synthetic",       action="store_true",
                        help="Dung du lieu gia (khong can tai ve)")
    parser.add_argument("--n-synthetic",     type=int, default=2000,
                        help="So mau moi lop (che do synthetic)")
    parser.add_argument("--download",        action="store_true",
                        help="Tai dataset N-BaIoT that tu UCI (~1 GB)")
    parser.add_argument("--ae-epochs",       type=int, default=AE_EPOCHS)
    parser.add_argument("--clf-epochs",      type=int, default=CLF_EPOCHS)
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Bo qua tien xu ly, dung file .npy co san")
    args = parser.parse_args()

    run(
        use_synthetic   = args.synthetic,
        n_synthetic     = args.n_synthetic,
        download        = args.download,
        ae_epochs       = args.ae_epochs,
        clf_epochs      = args.clf_epochs,
        skip_preprocess = args.skip_preprocess,
    )
