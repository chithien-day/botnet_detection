"""
preprocessing.py
================
Làm sạch dữ liệu thô N-BaIoT, chuẩn hoá đặc trưng, và phân chia
thành 3 tập: train / validation / test — sẵn sàng đưa vào PyTorch.

Quy trình:
  1. Làm sạch: loại bỏ NaN, Inf, giá trị âm
  2. Phân chia chiến lược (stratified split)
  3. Chuẩn hoá: StandardScaler chỉ fit trên tập train
  4. Lưu các mảng .npy và scaler.pkl xuống ổ cứng
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (DATA_PROC_DIR, TEST_SIZE, VAL_SIZE,
                    RANDOM_SEED, SAVED_MODELS)


# ─── Xác định cột đặc trưng ──────────────────────────────────────────────────
# Các cột này KHÔNG phải đặc trưng — loại khỏi ma trận X
NON_FEATURE_COLS = {"label", "label_id", "device"}


def get_feature_cols(df: pd.DataFrame) -> list:
    """Trả về danh sách tên cột đặc trưng (loại bỏ cột nhãn và thiết bị)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


# ─── Làm sạch dữ liệu ────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xử lý dữ liệu bẩn:
      - NaN (Not a Number): xảy ra khi đọc file lỗi hoặc phép chia cho 0
      - Inf (vô cực): đôi khi xuất hiện trong các đặc trưng thống kê
      - Giá trị âm: đặc trưng lưu lượng mạng vật lý không bao giờ âm
        (weight, mean packet size... >= 0)
    """
    feat_cols = get_feature_cols(df)
    df = df.copy()

    # Thay Inf và -Inf bằng NaN để xử lý chung
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df.dropna(subset=feat_cols, inplace=True)   # loại hàng có NaN
    after  = len(df)
    if before - after > 0:
        print(f"[preprocessing] Da bo {before - after} hang co NaN/Inf")

    # Clip âm về 0 — đặc trưng mạng không thể âm
    df[feat_cols] = df[feat_cols].clip(lower=0)
    return df.reset_index(drop=True)


# ─── Phân chia tập dữ liệu ───────────────────────────────────────────────────
def split(
    df:        pd.DataFrame,
    test_size: float = TEST_SIZE,   # tỉ lệ tập test (mặc định 20%)
    val_size:  float = VAL_SIZE,    # tỉ lệ tập val từ tổng (mặc định 10%)
    seed:      int   = RANDOM_SEED,
) -> tuple:
    """
    Phân chia chiến lược (stratified): giữ nguyên tỉ lệ lớp ở mỗi tập.
    Điều này quan trọng vì dataset thường bị mất cân bằng lớp.

    Kết quả: train=70%, val=10%, test=20% (tính trên tổng ban đầu)
    """
    # Bước 1: tách test trước
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label_id"]
    )

    # Bước 2: tách val từ phần còn lại
    # val_frac là tỉ lệ val so với (train+val), không phải so với tổng
    val_frac = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_frac, random_state=seed,
        stratify=train_val["label_id"]
    )
    print(f"[preprocessing] Split -> train={len(train)}, "
          f"val={len(val)}, test={len(test)}")
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


# ─── Chuẩn hoá đặc trưng ─────────────────────────────────────────────────────
def fit_scaler(train_df: pd.DataFrame) -> StandardScaler:
    """
    Fit StandardScaler CHỈ TRÊN TẬP TRAIN.

    StandardScaler: x_scaled = (x - mean) / std
    → Mỗi đặc trưng có mean=0, std=1 sau chuẩn hoá.

    QUAN TRỌNG: Chỉ fit trên train để tránh data leakage
    (không để thông tin từ val/test ảnh hưởng đến quá trình training).
    """
    feat_cols = get_feature_cols(train_df)
    scaler = StandardScaler()
    scaler.fit(train_df[feat_cols].values)
    return scaler


def apply_scaler(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    """
    Áp dụng scaler đã fit lên DataFrame, trả về numpy array float32.
    Dùng transform() (không fit lại) để val/test dùng cùng thống kê với train.
    """
    feat_cols = get_feature_cols(df)
    return scaler.transform(df[feat_cols].values).astype(np.float32)


# ─── Pipeline xử lý hoàn chỉnh ───────────────────────────────────────────────
def preprocess(df: pd.DataFrame, save: bool = True):
    """
    Chạy toàn bộ pipeline tiền xử lý từ đầu đến cuối.

    Trả về:
      X_train, X_val, X_test : np.ndarray float32, đã chuẩn hoá
      y_train, y_val, y_test : np.ndarray int64 (mã nhãn số nguyên)
      scaler                 : StandardScaler đã fit (dùng để xử lý dữ liệu mới)
      feature_cols           : danh sách tên cột đặc trưng

    save=True: lưu tất cả xuống data/processed/ và saved_models/scaler.pkl
    """
    df = clean(df)
    train_df, val_df, test_df = split(df)

    # Fit scaler trên train, transform tất cả 3 tập
    scaler  = fit_scaler(train_df)
    X_train = apply_scaler(train_df, scaler)
    X_val   = apply_scaler(val_df,   scaler)
    X_test  = apply_scaler(test_df,  scaler)

    # Lấy nhãn số nguyên (label_id) cho PyTorch
    y_train = train_df["label_id"].values.astype(np.int64)
    y_val   = val_df["label_id"].values.astype(np.int64)
    y_test  = test_df["label_id"].values.astype(np.int64)

    feat_cols = get_feature_cols(train_df)

    if save:
        # Lưu dưới dạng .npy để tải lại nhanh (numpy binary format)
        np.save(os.path.join(DATA_PROC_DIR, "X_train.npy"), X_train)
        np.save(os.path.join(DATA_PROC_DIR, "X_val.npy"),   X_val)
        np.save(os.path.join(DATA_PROC_DIR, "X_test.npy"),  X_test)
        np.save(os.path.join(DATA_PROC_DIR, "y_train.npy"), y_train)
        np.save(os.path.join(DATA_PROC_DIR, "y_val.npy"),   y_val)
        np.save(os.path.join(DATA_PROC_DIR, "y_test.npy"),  y_test)
        # Lưu scaler bằng joblib (pickle nhanh hơn)
        joblib.dump(scaler, os.path.join(SAVED_MODELS, "scaler.pkl"))
        print(f"[preprocessing] Da luu mang du lieu vao {DATA_PROC_DIR}")

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler, feat_cols


def load_processed():
    """
    Tải lại dữ liệu đã xử lý từ file .npy (nhanh hơn xử lý lại từ đầu).
    Dùng khi đã chạy preprocess() trước đó và muốn bỏ qua bước này.
    """
    X_train = np.load(os.path.join(DATA_PROC_DIR, "X_train.npy"))
    X_val   = np.load(os.path.join(DATA_PROC_DIR, "X_val.npy"))
    X_test  = np.load(os.path.join(DATA_PROC_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_PROC_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(DATA_PROC_DIR, "y_val.npy"))
    y_test  = np.load(os.path.join(DATA_PROC_DIR, "y_test.npy"))
    scaler  = joblib.load(os.path.join(SAVED_MODELS, "scaler.pkl"))
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler
