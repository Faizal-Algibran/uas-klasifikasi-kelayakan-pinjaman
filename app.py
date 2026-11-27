import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

st.set_page_config(
    page_title="Klasifikasi Kelayakan Pinjaman Nasabah",
    page_icon="🌳",
    layout="wide",
)

# CSS ringan untuk memperhalus kartu ringkasan & hasil prediksi
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .info-card {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .hasil-box {
            border-radius: 12px;
            padding: 18px 22px;
            margin-top: 12px;
            border-left: 6px solid;
        }
        .hasil-approved {
            background-color: rgba(22, 163, 74, 0.12);
            border-left-color: #16a34a;
        }
        .hasil-rejected {
            background-color: rgba(220, 38, 38, 0.12);
            border-left-color: #dc2626;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Sistem Klasifikasi Kelayakan Pinjaman Nasabah")
st.caption(
    "Klasifikasi status pengajuan pinjaman (`Approved` / `Rejected`) menggunakan "
    "**Decision Tree** (`scikit-learn`) berdasarkan pendapatan tahunan, jumlah pinjaman, "
    "dan skor kredit CIBIL."
)

FITUR = ["income_annum", "loan_amount", "cibil_score"]
TARGET = "loan_status"


@st.cache_data
def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df[TARGET] = df[TARGET].astype(str).str.strip()

    for col in FITUR:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=FITUR + [TARGET]).copy()
    return df


df = load_and_preprocess("data/loan_approval_dataset.csv")

# Sidebar kontrol model
with st.sidebar:
    st.header("Pengaturan Model")
    max_depth = st.slider(
        "Kedalaman Pohon (max_depth)",
        min_value=1,
        max_value=6,
        value=3,
        help="Membatasi jumlah level cabang pohon keputusan agar lebih mudah dibaca.",
    )
    test_size = st.selectbox(
        "Proporsi Data Uji (test_size)",
        options=[0.2, 0.3],
        index=0,
        format_func=lambda x: f"{int(x * 100)}% Uji / {int((1 - x) * 100)}% Latih",
    )
    st.markdown("---")
    st.markdown("**Fitur yang Digunakan:**")
    st.markdown("- `income_annum` (Pendapatan Tahunan)\n- `loan_amount` (Jumlah Pinjaman)\n- `cibil_score` (Skor Kredit CIBIL)")

# Split data & latih model Decision Tree
X = df[FITUR]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42,
    stratify=y,
)

model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)

# Baris metrik ringkasan di atas
m1, m2, m3, m4 = st.columns(4)
m1.metric("Akurasi Data Uji", f"{akurasi * 100:.2f}%")
m2.metric("Total Data Bersih", f"{len(df):,}")
m3.metric("Data Latih / Uji", f"{len(X_train):,} / {len(X_test):,}")
m4.metric("Approved / Rejected", f"{(y == 'Approved').sum():,} / {(y == 'Rejected').sum():,}")

st.markdown("")

tab_simulasi, tab_evaluasi, tab_data = st.tabs(
    ["Simulasi Prediksi", "Evaluasi & Pohon Keputusan", "Dataset"]
)

with tab_simulasi:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.subheader("Simulasi Prediksi Nasabah Baru")
    st.write("Masukkan data calon nasabah di bawah ini lalu klik **Prediksi Kelayakan Pinjaman**.")

    c1, c2, c3 = st.columns(3)
    with c1:
        income_input = st.number_input(
            "Pendapatan Tahunan (`income_annum`)",
            min_value=0,
            max_value=50000000,
            value=8000000,
            step=500000,
        )
        st.caption(f"Nilai terbaca: **{income_input:,}**")

    with c2:
        loan_input = st.number_input(
            "Jumlah Pinjaman (`loan_amount`)",
            min_value=0,
            max_value=100000000,
            value=15000000,
            step=500000,
        )
        st.caption(f"Nilai terbaca: **{loan_input:,}**")

    with c3:
        cibil_input = st.number_input(
            "Skor Kredit CIBIL (`cibil_score`)",
            min_value=300,
            max_value=900,
            value=750,
            step=10,
        )
        st.caption(f"Skor: **{cibil_input}** (rentang 300–900)")

    if st.button("Prediksi Kelayakan Pinjaman", type="primary"):
        data_baru = pd.DataFrame(
            [
                {
                    "income_annum": income_input,
                    "loan_amount": loan_input,
                    "cibil_score": cibil_input,
                }
            ]
        )
        prediksi = model.predict(data_baru)[0]
        proba = model.predict_proba(data_baru)[0]
        proba_dict = {kelas: f"{p * 100:.1f}%" for kelas, p in zip(model.classes_, proba)}

        if prediksi == "Approved":
            st.markdown(
                f"""
                <div class="hasil-box hasil-approved">
                    <h4 style="margin:0;">Hasil Klasifikasi: Approved (Layak / Disetujui)</h4>
                    <p style="margin:6px 0 0 0;">Keyakinan model pada daun pohon: <b>{proba_dict}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="hasil-box hasil-rejected">
                    <h4 style="margin:0;">Hasil Klasifikasi: Rejected (Tidak Disetujui)</h4>
                    <p style="margin:6px 0 0 0;">Keyakinan model pada daun pohon: <b>{proba_dict}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

with tab_evaluasi:
    col_kiri, col_kanan = st.columns([1, 1.45])

    with col_kiri:
        st.subheader("Metrik Evaluasi (Data Uji)")
        st.write(f"Akurasi pada **{len(X_test)}** data uji: **{akurasi * 100:.2f}%**")
        st.code(classification_report(y_test, y_pred), language="text")

    with col_kanan:
        st.subheader("Visualisasi Pohon Keputusan")
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_tree(
            model,
            feature_names=["Pendapatan Tahunan", "Jumlah Pinjaman", "Skor CIBIL"],
            class_names=list(model.classes_),
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
        )
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

with tab_data:
    st.subheader("Cuplikan Dataset Terbuka")
    st.write("Menampilkan 15 baris pertama dari kolom yang digunakan dan label target:")
    st.dataframe(df[["loan_id"] + FITUR + [TARGET]].head(15), use_container_width=True)