"""
Aplikasi Klasifikasi Naive Bayes dengan Streamlit
-------------------------------------------------
Jalankan dengan:
    pip install streamlit scikit-learn pandas numpy matplotlib
    streamlit run app_naive_bayes.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn import datasets
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

st.set_page_config(page_title="Naive Bayes Classifier", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
@st.cache_data
def load_builtin(name: str) -> pd.DataFrame:
    loaders = {
        "Iris": datasets.load_iris,
        "Wine": datasets.load_wine,
        "Breast Cancer": datasets.load_breast_cancer,
    }
    data = loaders[name](as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def build_model(kind: str, alpha: float, var_smoothing: float, binarize: float):
    """Membuat pipeline sesuai varian Naive Bayes."""
    if kind == "Gaussian NB":
        return Pipeline([("clf", GaussianNB(var_smoothing=var_smoothing))])
    # Varian lain butuh fitur non-negatif -> skala ke 0..1
    if kind == "Multinomial NB":
        clf = MultinomialNB(alpha=alpha)
    elif kind == "Complement NB":
        clf = ComplementNB(alpha=alpha)
    else:
        clf = BernoulliNB(alpha=alpha, binarize=binarize)
    return Pipeline([("scaler", MinMaxScaler()), ("clf", clf)])


def plot_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix")
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, int(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Sidebar: pengaturan
# ----------------------------------------------------------------------------
st.title("📊 Klasifikasi dengan Naive Bayes")
st.caption("Latih, evaluasi, dan uji model Naive Bayes langsung dari browser.")

with st.sidebar:
    st.header("⚙️ Pengaturan")

    source = st.radio("Sumber data", ["Dataset bawaan", "Upload CSV"])
    df = None

    if source == "Dataset bawaan":
        ds_name = st.selectbox("Pilih dataset", ["Iris", "Wine", "Breast Cancer"])
        df = load_builtin(ds_name)
        default_target = "target"
    else:
        file = st.file_uploader("Upload file CSV", type=["csv"])
        sep = st.selectbox("Pemisah kolom", [",", ";", "\t", "|"], index=0)
        if file is not None:
            df = pd.read_csv(file, sep=sep)
            default_target = df.columns[-1]

    st.divider()
    model_kind = st.selectbox(
        "Varian Naive Bayes",
        ["Gaussian NB", "Multinomial NB", "Bernoulli NB", "Complement NB"],
        help="Gaussian cocok untuk fitur kontinu. Varian lain memakai fitur yang diskalakan ke 0–1.",
    )

    var_smoothing, alpha, binarize = 1e-9, 1.0, 0.5
    if model_kind == "Gaussian NB":
        exp = st.slider("var_smoothing (10^x)", -12, -3, -9)
        var_smoothing = 10.0 ** exp
    else:
        alpha = st.slider("alpha (Laplace smoothing)", 0.01, 5.0, 1.0, 0.01)
        if model_kind == "Bernoulli NB":
            binarize = st.slider("Ambang binarisasi (setelah skala 0–1)", 0.0, 1.0, 0.5, 0.05)

    test_size = st.slider("Ukuran data uji", 0.1, 0.5, 0.2, 0.05)
    random_state = st.number_input("Random state", 0, 9999, 42)
    cv_folds = st.slider("Jumlah fold cross-validation", 2, 10, 5)

if df is None:
    st.info("👈 Upload file CSV di sidebar untuk memulai, atau pilih dataset bawaan.")
    st.stop()

# ----------------------------------------------------------------------------
# Pemilihan fitur & target
# ----------------------------------------------------------------------------
st.subheader("1. Data")
st.dataframe(df.head(20), use_container_width=True)
st.write(f"Jumlah baris: **{df.shape[0]}**, jumlah kolom: **{df.shape[1]}**")

col_t, col_f = st.columns([1, 2])
with col_t:
    target_col = st.selectbox(
        "Kolom target", df.columns, index=list(df.columns).index(default_target)
    )
with col_f:
    candidate = [c for c in df.columns if c != target_col]
    feature_cols = st.multiselect("Kolom fitur", candidate, default=candidate)

if not feature_cols:
    st.warning("Pilih minimal satu fitur.")
    st.stop()

data = df[feature_cols + [target_col]].dropna().copy()
if len(data) < len(df):
    st.caption(f"ℹ️ {len(df) - len(data)} baris dengan nilai kosong dihapus.")

# Encoding kolom kategorik
encoders = {}
X = data[feature_cols].copy()
for c in feature_cols:
    if not pd.api.types.is_numeric_dtype(X[c]):
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c].astype(str))
        encoders[c] = le

target_enc = LabelEncoder()
y = target_enc.fit_transform(data[target_col].astype(str))
class_names = [str(c) for c in target_enc.classes_]

if len(class_names) < 2:
    st.error("Kolom target harus memiliki minimal 2 kelas.")
    st.stop()
if len(class_names) > 30:
    st.error("Kolom target punya terlalu banyak kelas — kemungkinan bukan kolom kategori.")
    st.stop()

with st.expander("Distribusi kelas"):
    st.bar_chart(pd.Series(data[target_col].astype(str)).value_counts())

# ----------------------------------------------------------------------------
# Pelatihan & evaluasi
# ----------------------------------------------------------------------------
st.subheader("2. Pelatihan & Evaluasi")

if st.button("🚀 Latih Model", type="primary"):
    try:
        stratify = y if np.bincount(y).min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state), stratify=stratify
        )
        model = build_model(model_kind, alpha, var_smoothing, binarize)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cv_scores = None
        try:
            cv_scores = cross_val_score(
                build_model(model_kind, alpha, var_smoothing, binarize),
                X, y, cv=cv_folds, scoring="accuracy",
            )
        except ValueError:
            pass

        st.session_state["trained"] = {
            "model": model,
            "y_test": y_test,
            "y_pred": y_pred,
            "cv": cv_scores,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": feature_cols,
            "encoders": encoders,
            "classes": class_names,
            "X": X,
            "data": data,
        }
    except Exception as e:
        st.error(f"Gagal melatih model: {e}")

res = st.session_state.get("trained")

if res and res["features"] == feature_cols:
    y_test, y_pred = res["y_test"], res["y_pred"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Presisi (weighted)", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m3.metric("Recall (weighted)", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m4.metric("F1 (weighted)", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    st.caption(f"Data latih: {res['n_train']} baris · Data uji: {res['n_test']} baris")

    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(y_test, y_pred, labels=range(len(res["classes"])))
        st.pyplot(plot_confusion_matrix(cm, res["classes"]))
    with c2:
        report = classification_report(
            y_test, y_pred,
            labels=range(len(res["classes"])),
            target_names=res["classes"],
            output_dict=True, zero_division=0,
        )
        st.write("**Classification report**")
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    if res["cv"] is not None:
        st.write(
            f"**Cross-validation ({len(res['cv'])} fold):** "
            f"rata-rata akurasi = {res['cv'].mean():.3f} ± {res['cv'].std():.3f}"
        )

    # ------------------------------------------------------------------------
    # Prediksi data baru
    # ------------------------------------------------------------------------
    st.subheader("3. Prediksi Data Baru")
    model = res["model"]
    X_all = res["X"]
    raw = res["data"]

    inputs = {}
    cols = st.columns(3)
    for i, f in enumerate(feature_cols):
        with cols[i % 3]:
            if f in res["encoders"]:
                options = list(res["encoders"][f].classes_)
                choice = st.selectbox(f, options, key=f"in_{f}")
                inputs[f] = int(res["encoders"][f].transform([choice])[0])
            else:
                col = X_all[f].astype(float)
                inputs[f] = st.number_input(
                    f,
                    value=float(col.mean()),
                    min_value=float(col.min()),
                    max_value=float(col.max()),
                    key=f"in_{f}",
                    format="%.4f",
                )

    if st.button("🔮 Prediksi"):
        new_x = pd.DataFrame([inputs])[feature_cols]
        pred = model.predict(new_x)[0]
        proba = model.predict_proba(new_x)[0]

        st.success(f"Hasil prediksi: **{res['classes'][pred]}**")
        proba_df = pd.DataFrame({"Kelas": res["classes"], "Probabilitas": proba}).set_index("Kelas")
        st.bar_chart(proba_df)
        st.dataframe(proba_df.style.format("{:.4f}"), use_container_width=True)
elif res:
    st.info("Fitur berubah — klik **Latih Model** lagi untuk memperbarui hasil.")

st.divider()
st.caption("Dibuat dengan Streamlit & scikit-learn.")
