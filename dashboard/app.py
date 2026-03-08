# ============================================================
# dashboard/app.py  --  Streamlit Dashboard (Tiếng Việt)
# Cách chạy: streamlit run dashboard/app.py
# ============================================================

import os, sys, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

# Thêm thư mục gốc vào sys.path để import các module nội bộ
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (CLASS_NAMES, NUM_CLASSES, SAVED_MODELS,
                    DATA_PROC_DIR, DEVICE, AE_LATENT_DIM, N_FEATURES)

# ── Cấu hình giao diện Streamlit ─────────────────────────────────────────────
st.set_page_config(
    page_title="Phát Hiện Botnet IoT",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tuỳ chỉnh ────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    padding: 20px; border-radius: 12px; color: white;
    text-align: center; margin-bottom: 10px;
}
.metric-value { font-size: 2.2rem; font-weight: 700; }
.metric-label { font-size: 0.9rem; opacity: 0.85; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CÁC HÀM TIỆN ÍCH (cache để tăng tốc)
# ============================================================

@st.cache_resource
def load_models():
    """
    Tải Autoencoder và DNN Classifier từ file đã lưu.
    @st.cache_resource: chỉ tải 1 lần, chia sẻ giữa các session.
    """
    from models.autoencoder import load_autoencoder
    from models.classifier  import load_classifier
    try:
        ae  = load_autoencoder(device=DEVICE)   # mô hình giảm chiều
        clf = load_classifier(device=DEVICE)    # mô hình phân loại
        return ae, clf, True
    except Exception as e:
        return None, None, str(e)


@st.cache_data
def load_test_data():
    """
    Tải dữ liệu test đã xử lý trước:
    - Z_test : vector không gian ẩn 16 chiều của tập test
    - y_test : nhãn thật sự (0–10)
    - X_test : dữ liệu gốc 115 chiều, đã chuẩn hoá
    """
    try:
        Z = np.load(os.path.join(DATA_PROC_DIR, "Z_test.npy"))
        y = np.load(os.path.join(DATA_PROC_DIR, "y_test.npy"))
        X = np.load(os.path.join(DATA_PROC_DIR, "X_test.npy"))
        return Z, y, X, True
    except Exception as e:
        return None, None, None, str(e)


@st.cache_data
def load_results():
    """Đọc file results.json được lưu sau khi training."""
    path = os.path.join(SAVED_MODELS, "results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def compute_tsne(Z: np.ndarray, y: np.ndarray, n: int = 2000):
    """
    Tính t-SNE để hiển thị không gian ẩn (latent space) trong 2D.
    t-SNE: thuật toán giảm từ 16 chiều xuống 2 chiều để vẽ biểu đồ.
    """
    if len(Z) > n:
        idx = np.random.choice(len(Z), n, replace=False)
        Z, y = Z[idx], y[idx]
    z2d = TSNE(
        n_components=2,     # giảm xuống 2 chiều
        random_state=42,
        perplexity=35,
        init="pca",
        learning_rate="auto"
    ).fit_transform(Z)
    return z2d, y


def predict_single(ae, clf, x: np.ndarray):
    """
    Dự đoán loại traffic cho 1 mẫu duy nhất (115 features).
    Quy trình: x (115-dim) → Encoder → z (16-dim) → DNN → xác suất
    """
    from models.autoencoder import encode_dataset
    from models.classifier  import predict as clf_predict
    z = encode_dataset(ae, x[np.newaxis, :])        # thêm batch dimension
    pred, prob = clf_predict(clf, z, device=DEVICE)
    return pred[0], prob[0]


# ============================================================
# THANH BÊN (SIDEBAR)
# ============================================================
st.sidebar.title("🛡️ Phát Hiện Botnet IoT")
st.sidebar.markdown("**Autoencoder + DNN | Dataset N-BaIoT**")
st.sidebar.divider()

page = st.sidebar.radio(
    "Chuyển trang",
    [
        "📊 Tổng Quan",
        "🔍 Không Gian Ẩn (Latent)",
        "📈 Hiệu Suất Mô Hình",
        "🔮 Dự Đoán Trực Tiếp",
        "📂 Thông Tin Dataset",
    ],
    label_visibility="collapsed",
)

# Tải tài nguyên
ae, clf, model_status = load_models()
Z_test, y_test, X_test, data_status = load_test_data()
results_saved = load_results()

# Kiểm tra xem đã có mô hình chưa
trained = model_status is True and data_status is True


# ============================================================
# TRANG 1: TỔNG QUAN
# ============================================================
if page == "📊 Tổng Quan":
    st.title("🛡️ Phát Hiện Botnet IoT bằng Deep Learning")
    st.markdown(
        "**Phương pháp:** Giảm Chiều (Autoencoder) + Phân Loại (DNN) "
        "trên dataset N-BaIoT"
    )
    st.divider()

    if not trained:
        st.warning(
            "⚠️ Mô hình chưa được train. "
            "Chạy lệnh: `python main.py --synthetic` trước."
        )
    else:
        # Lấy chỉ số từ file kết quả
        accuracy    = results_saved.get("accuracy", 0)
        f1_weighted = results_saved.get("weighted_f1", 0)
        latent_dim  = results_saved.get("latent_dim", AE_LATENT_DIM)
        orig_dim    = results_saved.get("original_dim", N_FEATURES)
        comp_ratio  = results_saved.get("compression_ratio",
                                         round(orig_dim / latent_dim, 1))

        # 4 thẻ chỉ số chính
        c1, c2, c3, c4 = st.columns(4)
        for col, val, label, color in [
            (c1, f"{accuracy*100:.2f}%",     "Độ Chính Xác",        "#667eea"),
            (c2, f"{f1_weighted*100:.2f}%",  "F1-Score (Weighted)", "#11998e"),
            (c3, f"{orig_dim} → {latent_dim}", "Giảm Chiều",        "#f7971e"),
            (c4, f"{comp_ratio}×",           "Tỉ Lệ Nén",           "#e96c6c"),
        ]:
            col.markdown(f"""
            <div class="metric-card" style="background:{color};">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # Giải thích kiến trúc
        st.subheader("Kiến Trúc Mô Hình")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            **Autoencoder — Giảm chiều từ 115 xuống 16**
            ```
            Đầu vào : 115 đặc trưng lưu lượng mạng
            Encoder :
              Lớp 1: Linear(115→64) + BatchNorm + ReLU
              Lớp 2: Linear(64 →32) + BatchNorm + ReLU
              Latent: Linear(32 →16)  ← bottleneck (nút cổ chai)
            Decoder :
              Lớp 1: Linear(16 →32) + BatchNorm + ReLU
              Lớp 2: Linear(32 →64) + BatchNorm + ReLU
              Đầu ra: Linear(64 →115)  ← tái tạo đầu vào
            Hàm mất mát: MSELoss
            ```
            """)
        with col_b:
            st.markdown("""
            **DNN Classifier — Phân loại trên latent space**
            ```
            Đầu vào : 16 (vector từ Encoder)
            Lớp 1  : Linear(16 →128) + BatchNorm + ReLU
            Lớp 2  : Linear(128→64 ) + BatchNorm + ReLU
            Lớp 3  : Linear(64 →32 ) + BatchNorm + ReLU
            Đầu ra : Linear(32 →11 )  softmax
            Hàm mất mát: CrossEntropyLoss
            Số lớp : 11 (benign + 5 Mirai + 5 BASHLITE)
            ```
            """)

        # Biểu đồ phân phối lớp
        st.divider()
        st.subheader("Phân Phối Lớp Trong Tập Test")
        if y_test is not None:
            counts = {
                CLASS_NAMES[c]: int((y_test == c).sum())
                for c in np.unique(y_test)
            }
            df_cnt = (pd.DataFrame.from_dict(counts, orient="index",
                                              columns=["Số mẫu"])
                        .reset_index()
                        .rename(columns={"index": "Loại traffic"}))
            fig = px.bar(
                df_cnt, x="Loại traffic", y="Số mẫu",
                color="Loại traffic",
                color_discrete_sequence=px.colors.qualitative.Vivid,
                title="Số Mẫu Mỗi Loại Traffic Trong Tập Test",
            )
            fig.update_layout(showlegend=False, xaxis_tickangle=-40)
            st.plotly_chart(fig, use_container_width=True)

        # Quy trình xử lý
        st.divider()
        st.subheader("Quy Trình Xử Lý Dữ Liệu")
        st.markdown("""
        ```
        Dữ liệu mạng IoT thô (115 đặc trưng thống kê)
                │
                ▼
        Chuẩn hoá — StandardScaler  ← tránh đặc trưng lớn lấn át đặc trưng nhỏ
                │
                ▼
        Autoencoder Encoder          ← HỌC biểu diễn gọn hơn (16 chiều)
        115 → 64 → 32 → 16
                │
                ▼
        DNN Classifier               ← PHÂN LOẠI trên biểu diễn gọn
        16 → 128 → 64 → 32 → 11 lớp
                │
                ▼
        Kết quả: loại traffic (benign / tên tấn công)
        ```
        """)


# ============================================================
# TRANG 2: KHÔNG GIAN ẨN (LATENT SPACE)
# ============================================================
elif page == "🔍 Không Gian Ẩn (Latent)":
    st.title("🔍 Hình Ảnh Hoá Không Gian Ẩn của Autoencoder")
    st.markdown(
        "t-SNE nén 16 chiều (không gian ẩn) xuống 2 chiều để vẽ biểu đồ. "
        "Mỗi điểm = 1 gói tin mạng, màu sắc = loại traffic."
    )

    if not trained:
        st.warning("⚠️ Chạy training trước: `python main.py --synthetic`")
    else:
        n_pts = st.slider(
            "Số điểm cần hiển thị (càng nhiều càng chậm)",
            500, 5000, 2000, 250
        )

        if st.button("▶ Tính t-SNE và Vẽ Biểu Đồ", type="primary"):
            with st.spinner("Đang tính t-SNE (có thể mất ~30 giây)..."):
                z2d, ys = compute_tsne(Z_test, y_test, n=n_pts)

            df_tsne = pd.DataFrame({
                "x": z2d[:, 0], "y": z2d[:, 1],
                "Loại traffic": [CLASS_NAMES[c] for c in ys],
            })
            fig_tsne = px.scatter(
                df_tsne, x="x", y="y",
                color="Loại traffic",
                color_discrete_sequence=px.colors.qualitative.Dark24,
                title="t-SNE: Không Gian Ẩn 16 Chiều (Hiển Thị 2D)",
                labels={"x": "t-SNE 1", "y": "t-SNE 2"},
                opacity=0.7,
            )
            fig_tsne.update_traces(marker=dict(size=4))
            fig_tsne.update_layout(legend_title="Loại Traffic")
            st.plotly_chart(fig_tsne, use_container_width=True)

            st.info(
                "💡 Nếu các nhóm màu tách biệt nhau rõ ràng → Autoencoder "
                "đã học được biểu diễn phân biệt tốt giữa các lớp."
            )
        else:
            st.info("Bấm nút trên để vẽ biểu đồ t-SNE.")

        # Phân phối của từng chiều trong không gian ẩn
        st.divider()
        st.subheader("Phân Phối Giá Trị 8 Chiều Đầu của Không Gian Ẩn")
        st.markdown(
            "Mỗi histogram thể hiện phân phối giá trị 1 chiều trong "
            "không gian ẩn, phân tách theo loại traffic."
        )
        if Z_test is not None:
            n_show = min(8, Z_test.shape[1])
            cols = st.columns(4)
            for i in range(n_show):
                with cols[i % 4]:
                    fig_h = go.Figure()
                    for cls in np.unique(y_test):
                        mask = y_test == cls
                        fig_h.add_trace(go.Histogram(
                            x=Z_test[mask, i], name=CLASS_NAMES[cls],
                            opacity=0.5, nbinsx=40,
                        ))
                    fig_h.update_layout(
                        title=f"Chiều ẩn #{i+1}",
                        barmode="overlay", height=250,
                        showlegend=(i == 0),
                        margin=dict(l=20, r=10, t=40, b=20),
                    )
                    st.plotly_chart(fig_h, use_container_width=True)


# ============================================================
# TRANG 3: HIỆU SUẤT MÔ HÌNH
# ============================================================
elif page == "📈 Hiệu Suất Mô Hình":
    st.title("📈 Hiệu Suất Mô Hình Trên Tập Test")

    if not trained:
        st.warning("⚠️ Chạy training trước: `python main.py --synthetic`")
    else:
        from models.classifier import predict as clf_predict

        with st.spinner("Đang chạy dự đoán trên tập test..."):
            y_pred, y_prob = clf_predict(clf, Z_test, device=DEVICE)

        present = np.unique(y_test).tolist()
        names   = [CLASS_NAMES[i] for i in present]
        cm      = confusion_matrix(y_test, y_pred, labels=present)

        # --- Ma trận nhầm lẫn ---
        st.subheader("Ma Trận Nhầm Lẫn (Confusion Matrix)")
        st.markdown(
            "**Hàng** = nhãn thật, **Cột** = nhãn dự đoán. "
            "Đường chéo chính = dự đoán đúng (càng đậm càng tốt)."
        )
        fig_cm = px.imshow(
            cm, x=names, y=names,
            color_continuous_scale="Blues",
            labels=dict(x="Dự đoán", y="Thật sự", color="Số mẫu"),
            title="Ma Trận Nhầm Lẫn — Phát Hiện Botnet IoT",
            text_auto=True,
        )
        fig_cm.update_layout(xaxis_tickangle=-40)
        st.plotly_chart(fig_cm, use_container_width=True)

        # --- Chỉ số từng lớp ---
        st.divider()
        st.subheader("Chỉ Số Theo Từng Lớp")
        st.markdown("""
        - **Precision**: Trong số mẫu bị dự đoán là lớp X, bao nhiêu % thật sự đúng?
        - **Recall**: Trong số mẫu thật sự là lớp X, mô hình phát hiện đúng bao nhiêu %?
        - **F1-Score**: Trung bình điều hoà của Precision và Recall.
        """)

        from sklearn.metrics import classification_report
        rpt = classification_report(
            y_test, y_pred, labels=present,
            target_names=names, output_dict=True,
        )
        rows = {k: v for k, v in rpt.items()
                if isinstance(v, dict) and k not in
                {"accuracy", "macro avg", "weighted avg"}}
        df_rpt = pd.DataFrame(rows).T.reset_index()
        df_rpt.columns = ["Lớp", "Precision", "Recall", "F1", "Số mẫu"]
        df_rpt = df_rpt.sort_values("F1", ascending=False)

        fig_f1 = px.bar(
            df_rpt.melt(id_vars="Lớp", value_vars=["Precision", "Recall", "F1"]),
            x="Lớp", y="value", color="variable", barmode="group",
            title="Precision / Recall / F1 Theo Từng Lớp",
            labels={"value": "Điểm số", "variable": "Chỉ số"},
            color_discrete_sequence=["#667eea", "#11998e", "#f7971e"],
        )
        fig_f1.update_layout(xaxis_tickangle=-40, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_f1, use_container_width=True)

        # Bảng chi tiết với gradient màu theo F1
        st.dataframe(
            df_rpt.style.background_gradient(subset=["F1"], cmap="RdYlGn"),
            use_container_width=True,
        )

        # Tổng kết
        st.divider()
        st.subheader("Tổng Kết Hiệu Suất")
        m1, m2, m3 = st.columns(3)
        m1.metric("Độ Chính Xác (Accuracy)",
                  f"{(y_pred == y_test).mean()*100:.2f}%")
        m2.metric("F1 Trung Bình (Macro)",
                  f"{rpt['macro avg']['f1-score']*100:.2f}%")
        m3.metric("F1 Có Trọng Số (Weighted)",
                  f"{rpt['weighted avg']['f1-score']*100:.2f}%")


# ============================================================
# TRANG 4: DỰ ĐOÁN TRỰC TIẾP
# ============================================================
elif page == "🔮 Dự Đoán Trực Tiếp":
    st.title("🔮 Dự Đoán Loại Traffic Mạng IoT")
    st.markdown(
        "Nhập giá trị đặc trưng hoặc upload file CSV để phân loại "
        "lưu lượng mạng IoT."
    )

    if not trained:
        st.warning("⚠️ Chạy training trước: `python main.py --synthetic`")
    else:
        tab1, tab2 = st.tabs(["📁 Upload File CSV", "✏️ Nhập Thủ Công"])

        # ── Tab 1: Upload CSV ─────────────────────────────────────────────────
        with tab1:
            st.markdown("""
            **Định dạng file CSV:**
            - 115 cột đặc trưng, không cần dòng header
            - Mỗi hàng = 1 gói tin mạng cần phân loại
            """)
            uploaded = st.file_uploader(
                "Chọn file CSV (115 cột, không header)", type=["csv"]
            )
            if uploaded:
                df_up = pd.read_csv(uploaded, header=None)
                st.write(f"Đã tải: **{len(df_up)} mẫu**")

                if df_up.shape[1] == N_FEATURES:
                    if st.button("▶ Phân Loại", key="btn_csv"):
                        X_up = df_up.values.astype(np.float32)
                        from models.autoencoder import encode_dataset
                        from models.classifier  import predict as clf_predict

                        # Bước 1: Giảm chiều bằng Encoder
                        Z_up = encode_dataset(ae, X_up)
                        # Bước 2: Phân loại bằng DNN
                        preds, probs = clf_predict(clf, Z_up, device=DEVICE)

                        df_up["Dự đoán"]   = [CLASS_NAMES[p] for p in preds]
                        df_up["Độ tin cậy"] = probs.max(axis=1).round(4)
                        st.dataframe(
                            df_up[["Dự đoán", "Độ tin cậy"]],
                            use_container_width=True
                        )

                        # Biểu đồ tròn: phân phối loại traffic phát hiện
                        fig_pie = px.pie(
                            df_up, names="Dự đoán",
                            title="Phân Phối Loại Traffic Phát Hiện",
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.error(
                        f"File phải có **115 cột**, "
                        f"file của bạn có {df_up.shape[1]} cột."
                    )

        # ── Tab 2: Nhập thủ công ──────────────────────────────────────────────
        with tab2:
            st.markdown("Điều chỉnh slider để giả lập đặc trưng lưu lượng mạng IoT:")
            x_manual = np.zeros(N_FEATURES, dtype=np.float32)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Nhóm H (thống kê theo IP nguồn):**")
                x_manual[0]  = st.slider(
                    "H: Số gói tin (cửa sổ 100ms)", 0.0, 500.0, 1.0
                )
                x_manual[1]  = st.slider(
                    "H: Kích thước trung bình (byte)", 0.0, 1500.0, 500.0
                )
                x_manual[5]  = st.slider(
                    "HH: Số gói tin cặp IP (100ms)", 0.0, 500.0, 1.0
                )
                x_manual[10] = st.slider(
                    "HH: Kích thước trung bình", 0.0, 1500.0, 500.0
                )
            with col2:
                st.markdown("**Nhóm HpHp (thống kê theo cổng nguồn–đích):**")
                x_manual[20] = st.slider(
                    "HpHp: Trọng số", 0.0, 200.0, 1.0
                )
                x_manual[30] = st.slider(
                    "HH_jit: Jitter trung bình (giây)", 0.0, 0.1, 0.001,
                    step=0.001
                )
                x_manual[50] = st.slider(
                    "H: Độ lệch chuẩn (500ms)", 0.0, 500.0, 10.0
                )
                x_manual[80] = st.slider(
                    "HH: Độ lớn", 0.0, 1000.0, 5.0
                )

            if st.button("▶ Phân Loại Mẫu Này", key="btn_manual",
                         type="primary"):
                pred_id, prob = predict_single(ae, clf, x_manual)
                confidence = prob[pred_id] * 100

                # Hiển thị kết quả
                if pred_id == 0:
                    st.success(
                        f"✅ Kết quả: **{CLASS_NAMES[pred_id].upper()}** "
                        f"(Traffic bình thường) — Độ tin cậy: {confidence:.1f}%"
                    )
                else:
                    st.error(
                        f"🚨 CẢNH BÁO TẤN CÔNG: "
                        f"**{CLASS_NAMES[pred_id].upper()}** "
                        f"— Độ tin cậy: {confidence:.1f}%"
                    )

                # Biểu đồ xác suất từng lớp
                fig_prob = go.Figure(go.Bar(
                    x=[CLASS_NAMES[i] for i in range(NUM_CLASSES)],
                    y=prob * 100,
                    marker_color=[
                        "#e96c6c" if i != 0 else "#11998e"
                        for i in range(NUM_CLASSES)
                    ],
                ))
                fig_prob.update_layout(
                    title="Xác Suất Dự Đoán Cho Từng Lớp (%)",
                    xaxis_tickangle=-40,
                    yaxis_title="Xác suất (%)",
                    yaxis_range=[0, 105],
                )
                st.plotly_chart(fig_prob, use_container_width=True)


# ============================================================
# TRANG 5: THÔNG TIN DATASET
# ============================================================
elif page == "📂 Thông Tin Dataset":
    st.title("📂 Thông Tin Dataset N-BaIoT")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Giới Thiệu N-BaIoT
        - **Tên đầy đủ:** Network-Based Anomaly Detection of IoT Botnet Attacks
        - **Nguồn:** UCI ML Repository (chính thức)
        - **Tác giả:** Meidan et al. (2018) — Đại học Ben-Gurion, Israel
        - **Số thiết bị:** 9 thiết bị IoT thương mại thực tế
        - **Số đặc trưng:** 115 đặc trưng thống kê lưu lượng mạng
        - **Botnet:** Mirai, BASHLITE (Gafgyt)
        - **Biến thể tấn công:** 10 loại (5 Mirai + 5 BASHLITE)
        """)
    with col2:
        st.markdown("""
        ### 115 Đặc Trưng Chia Thành 4 Nhóm

        | Nhóm       | Mô tả                                        |
        |------------|----------------------------------------------|
        | **H**      | Thống kê gói tin từ cùng IP nguồn            |
        | **HH**     | Thống kê cặp IP nguồn → IP đích             |
        | **HpHp**   | Thống kê cặp cổng nguồn → cổng đích         |
        | **HH_jit** | Jitter (độ trễ biến thiên) giữa các gói tin |

        **Cửa sổ thời gian:** 100ms, 500ms, 1.5s, 10s, 60s

        **Thống kê mỗi cửa sổ:** trọng số, trung bình, độ lệch chuẩn,
        bán kính, độ lớn, hiệp phương sai, tương quan
        """)

    st.divider()

    # Bảng 11 lớp traffic
    st.subheader("11 Lớp Traffic Trong Dataset")
    data_classes = {
        "Lớp":       CLASS_NAMES,
        "Phân loại": ["Bình thường"] + ["BASHLITE"]*5 + ["Mirai"]*5,
        "Mã nhãn":   list(range(11)),
        "Mô tả": [
            "Traffic IoT bình thường (không có tấn công)",
            "BASHLITE: Kết hợp nhiều kiểu tấn công (combo)",
            "BASHLITE: Gửi nhiều gói tin rác (junk)",
            "BASHLITE: Quét cổng mở (port scan)",
            "BASHLITE: Làm nghẽn kết nối TCP (flood)",
            "BASHLITE: Làm nghẽn lưu lượng UDP (flood)",
            "Mirai: Làm nghẽn bằng gói ACK",
            "Mirai: Quét cổng để tìm thiết bị đích",
            "Mirai: Tấn công SYN Flood",
            "Mirai: Làm nghẽn lưu lượng UDP",
            "Mirai: UDP không có payload (plain)",
        ],
    }
    df_classes = pd.DataFrame(data_classes)

    def highlight_type(val):
        if val == "Bình thường":
            return "background-color: #d4edda; color: #155724"
        elif val in ["BASHLITE", "Mirai"]:
            return "background-color: #f8d7da; color: #721c24"
        return ""

    st.dataframe(
        df_classes.style.applymap(highlight_type, subset=["Phân loại"]),
        use_container_width=True,
    )

    st.divider()

    # Thiết bị IoT
    st.subheader("9 Thiết Bị IoT Trong Dataset")
    devices_data = [
        ("Danmini Doorbell",            "Chuông cửa thông minh"),
        ("Ecobee Thermostat",           "Máy điều nhiệt thông minh"),
        ("Ennio Doorbell",              "Chuông cửa"),
        ("Philips B120N10 Baby Monitor","Máy theo dõi trẻ em"),
        ("Provision PT-737E Camera",    "Camera an ninh"),
        ("Provision PT-838 Camera",     "Camera an ninh"),
        ("Samsung SNH-1011-N Webcam",   "Webcam"),
        ("SimpleHome XCS7-1002 Camera", "Camera an ninh"),
        ("SimpleHome XCS7-1003 Camera", "Camera an ninh"),
    ]
    df_devices = pd.DataFrame(devices_data, columns=["Thiết bị", "Loại"])
    col_tb, col_chart = st.columns([1, 1])
    with col_tb:
        st.dataframe(df_devices, use_container_width=True)
    with col_chart:
        fig_dev = px.pie(df_devices, names="Loại",
                         title="Phân Loại Thiết Bị IoT")
        st.plotly_chart(fig_dev, use_container_width=True)

    st.divider()

    # Tại sao bài toán này quan trọng
    st.subheader("Tại Sao Phát Hiện Botnet IoT Quan Trọng?")
    st.markdown("""
    - **IoT Botnet** là mạng các thiết bị IoT bị nhiễm mã độc, dùng để
      thực hiện các cuộc tấn công DDoS quy mô lớn.
    - **Mirai botnet** (2016) đã tấn công làm sập nhiều website lớn như
      Twitter, Reddit, GitHub bằng cách chiếm quyền kiểm soát hàng triệu
      camera IP, router IoT.
    - **Phát hiện sớm** giúp ngăn chặn thiết bị bị sử dụng để tấn công
      trước khi gây hại nghiêm trọng.
    - **Deep Learning** giúp phát hiện các mẫu tấn công phức tạp mà các
      phương pháp truyền thống khó nhận ra.
    """)


# ── Footer ────────────────────────────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.markdown("""
**Công nghệ sử dụng:**
- 🔥 PyTorch (Autoencoder + DNN)
- 🌐 Streamlit (Dashboard)
- 📊 scikit-learn (Đánh giá)
- 📈 Plotly (Biểu đồ tương tác)
""")
st.sidebar.markdown(
    "📄 Dataset: [N-BaIoT (UCI ML Repository)]"
    "(https://archive.ics.uci.edu/ml/datasets/"
    "detection_of_IoT_botnet_attacks_N_BaIoT)"
)
