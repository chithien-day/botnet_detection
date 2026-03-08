"""
data_loader.py
==============
Tải hoặc tạo dataset N-BaIoT, trả về một DataFrame thống nhất.

Cấu trúc thư mục N-BaIoT thật (sau khi giải nén):
  N-BaIoT/
    Danmini_Doorbell/
      benign_traffic.csv
      mirai_attacks/  ack.csv  scan.csv  syn.csv  udp.csv  udpplain.csv
      gafgyt_attacks/ combo.csv junk.csv scan.csv tcp.csv  udp.csv
    Ecobee_Thermostat/
      ...

Vì dataset thật nặng ~1 GB, module này còn cung cấp hàm
generate_synthetic_nbaiot() để kiểm thử nhanh mà không cần tải về.
"""
import os
import zipfile
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (DATA_RAW_DIR, DEVICE_NAMES, ATTACK_TYPES,
                    CLASS_NAMES, N_FEATURES, RANDOM_SEED)


# URL chính thức của dataset trên UCI ML Repository (cập nhật theo cấu trúc mới)
UCI_BASE = (
    "https://archive.ics.uci.edu/static/public/442/"
    "detection+of+iot+botnet+attacks+n+baiot.zip"
)


# ─── Kiểm tra zip có hợp lệ không ────────────────────────────────────────────
def _is_valid_zip(path: str) -> bool:
    """
    Kiểm tra file zip có đầy đủ (có end-of-central-directory) không.
    Zip bị ngắt giữa chừng sẽ thiếu EOCD signature ở cuối file.
    """
    try:
        with open(path, "rb") as f:
            content = f.read()
        return b"PK\x05\x06" in content
    except Exception:
        return False


# ─── Hàm tải file với progress bar ───────────────────────────────────────────
def _download_file(url: str, dest: str) -> None:
    """
    Tải file từ URL với thanh tiến trình (stream download).
    - timeout=(10, None): 10s kết nối, không giới hạn thời gian đọc
      (cần thiết cho file lớn ~1.7 GB, tránh bị ngắt giữa chừng)
    - chunk_size=65536: chunk 64 KB thay vì 8 KB để tải nhanh hơn
    """
    r = requests.get(url, stream=True, timeout=(10, None))
    r.raise_for_status()   # ném lỗi nếu HTTP status != 200
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=os.path.basename(dest),
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
            bar.update(len(chunk))   # cập nhật progress bar


# ─── Tải dataset thật từ UCI ─────────────────────────────────────────────────
def download_nbaiot(force: bool = False) -> str:
    """
    Tải và giải nén dataset N-BaIoT nếu chưa có.
    - Tự động xóa và tải lại nếu file zip bị hỏng/tải dở.
    - force=True: tải lại dù đã có (dùng khi muốn cập nhật).
    Trả về đường dẫn thư mục đã giải nén.
    """
    zip_path = os.path.join(DATA_RAW_DIR, "N-BaIoT.zip")

    # Xóa file cũ nếu bị hỏng (tải dở)
    if os.path.exists(zip_path) and not _is_valid_zip(zip_path):
        print("[data_loader] Phat hien file zip bi hong (tai do), xoa va tai lai...")
        os.remove(zip_path)

    if not os.path.exists(zip_path) or force:
        print("[data_loader] Dang tai N-BaIoT dataset (~1.7 GB, co the mat 10-30 phut)...")
        _download_file(UCI_BASE, zip_path)

    extract_dir = os.path.join(DATA_RAW_DIR, "N-BaIoT")
    if not os.path.exists(extract_dir) or force:
        print("[data_loader] Dang giai nen...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return extract_dir


# ─── Đọc dataset thật từ ổ cứng ──────────────────────────────────────────────
def load_nbaiot_from_disk(root_dir: str) -> pd.DataFrame:
    """
    Đọc dataset N-BaIoT từ cấu trúc flat file:
      {root_dir}/{device_num}.{label_parts...}.csv
    Ví dụ: 1.benign.csv, 1.mirai.ack.csv, 2.gafgyt.combo.csv

    device_num 1–9 tương ứng với 9 thiết bị trong DEVICE_NAMES.
    label được tạo bằng cách ghép các phần sau device_num với dấu '_'.
    """
    frames = []
    # Ánh xạ số thứ tự (1-based) → tên thiết bị
    device_map = {str(i + 1): name for i, name in enumerate(DEVICE_NAMES)}

    for fname in sorted(os.listdir(root_dir)):
        if not fname.endswith(".csv"):
            continue
        parts = fname[:-4].split(".")          # bỏ ".csv", tách theo "."
        if len(parts) < 2:
            continue
        device_num = parts[0]
        device = device_map.get(device_num)
        if device is None:
            continue

        # Ghép phần còn lại thành nhãn: "mirai.ack" → "mirai_ack"
        label = "_".join(parts[1:])
        fpath = os.path.join(root_dir, fname)

        try:
            df = pd.read_csv(fpath, header=0)
            df["label"]  = label
            df["device"] = device
            frames.append(df)
        except Exception as e:
            print(f"  [canh bao] Khong doc duoc {fpath}: {e}")

    combined = pd.concat(frames, ignore_index=True)
    # Chuyển nhãn chuỗi thành mã số nguyên để dùng trong PyTorch
    combined["label_id"] = combined["label"].map(ATTACK_TYPES)
    return combined


# ─── Tạo dataset giả (synthetic) ─────────────────────────────────────────────
def generate_synthetic_nbaiot(
    n_samples_per_class: int = 2000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Tạo dataset N-BaIoT giả để kiểm thử nhanh — không cần tải về.

    Nguyên lý:
      - Mỗi lớp được lấy mẫu từ phân phối Gaussian (normal) riêng
      - Vector trung bình (mean) khác nhau theo từng lớp để mô hình
        có thể phân biệt được
      - Giá trị âm bị clip về 0 (đặc trưng mạng không âm)

    Dữ liệu synthetic KHÔNG phản ánh mẫu thật của N-BaIoT, chỉ dùng
    để kiểm tra pipeline hoạt động đúng trước khi dùng dữ liệu thật.
    """
    rng = np.random.default_rng(seed)
    feature_cols = [f"f{i}" for i in range(N_FEATURES)]
    frames = []

    for label, label_id in ATTACK_TYPES.items():
        # Mỗi lớp có vector trung bình riêng — nhân với (label_id+1) để tách xa
        mean = rng.uniform(0.0, 10.0, size=N_FEATURES) * (label_id + 1)
        # Ma trận hiệp phương sai đường chéo (đơn giản, các chiều độc lập)
        cov  = np.eye(N_FEATURES) * rng.uniform(0.5, 2.0)
        X    = rng.multivariate_normal(mean, cov, size=n_samples_per_class)
        X    = np.abs(X)   # đặc trưng lưu lượng mạng không âm

        df = pd.DataFrame(X, columns=feature_cols)
        df["label"]    = label
        df["label_id"] = label_id
        df["device"]   = rng.choice(DEVICE_NAMES)
        frames.append(df)

    # Trộn ngẫu nhiên toàn bộ dataset trước khi trả về
    return pd.concat(frames, ignore_index=True).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)


# ─── Hàm entry point chính ───────────────────────────────────────────────────
def get_dataset(
    use_synthetic: bool = False,
    download:      bool = False,
    n_synthetic:   int  = 2000,
) -> pd.DataFrame:
    """
    Hàm duy nhất để lấy dataset — tự động chọn nguồn phù hợp.

    Tham số:
      use_synthetic : True  → dùng dữ liệu giả (nhanh, không cần mạng)
      download      : True  → tải dataset thật từ UCI (~1 GB)
      n_synthetic   : số mẫu mỗi lớp khi dùng synthetic
    """
    if use_synthetic:
        print(f"[data_loader] Tao du lieu synthetic N-BaIoT "
              f"({n_synthetic} mau/lop x {len(ATTACK_TYPES)} lop)...")
        return generate_synthetic_nbaiot(n_samples_per_class=n_synthetic)

    # Thử đọc từ ổ cứng trước
    extract_dir = os.path.join(DATA_RAW_DIR, "N-BaIoT")
    if not os.path.isdir(extract_dir):
        if download:
            extract_dir = download_nbaiot()
        else:
            raise FileNotFoundError(
                "Khong tim thay dataset N-BaIoT. "
                "Dung --download de tai ve hoac --synthetic de dung du lieu gia."
            )

    print("[data_loader] Dang doc N-BaIoT tu o cung...")
    return load_nbaiot_from_disk(extract_dir)
