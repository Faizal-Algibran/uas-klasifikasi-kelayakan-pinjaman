import base64
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from django.conf import settings
from django.shortcuts import render
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

FITUR = ["income_annum", "loan_amount", "cibil_score"]
TARGET = "loan_status"


def latih_model(max_depth=3, test_size=0.2):
    csv_path = Path(settings.BASE_DIR) / "data" / "loan_approval_dataset.csv"
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df[TARGET] = df[TARGET].astype(str).str.strip()

    for col in FITUR:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FITUR + [TARGET]).copy()

    X = df[FITUR]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)
    laporan = classification_report(y_test, y_pred)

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
    buffer = BytesIO()
    plt.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)
    tree_base64 = base64.b64encode(buffer.read()).decode("utf-8")

    n_approved = int((y == "Approved").sum())
    n_rejected = int((y == "Rejected").sum())

    return (
        model,
        akurasi,
        laporan,
        tree_base64,
        len(df),
        len(X_train),
        len(X_test),
        n_approved,
        n_rejected,
    )


def index(request):
    max_depth = int(request.POST.get("max_depth", request.GET.get("max_depth", 3)))
    max_depth = max(1, min(6, max_depth))

    (
        model,
        akurasi,
        laporan,
        tree_base64,
        total_data,
        n_train,
        n_test,
        n_approved,
        n_rejected,
    ) = latih_model(max_depth=max_depth, test_size=0.2)

    hasil_prediksi = None
    proba_items = []
    input_data = {
        "income_annum": 8000000,
        "loan_amount": 15000000,
        "cibil_score": 750,
    }

    if request.method == "POST":
        input_data["income_annum"] = int(request.POST.get("income_annum", 8000000))
        input_data["loan_amount"] = int(request.POST.get("loan_amount", 15000000))
        input_data["cibil_score"] = int(request.POST.get("cibil_score", 750))

        df_baru = pd.DataFrame([input_data])
        hasil_prediksi = model.predict(df_baru)[0]
        probs = model.predict_proba(df_baru)[0]
        proba_items = [
            {"kelas": kelas, "persen": f"{p * 100:.1f}%"}
            for kelas, p in zip(model.classes_, probs)
        ]

    context = {
        "max_depth": max_depth,
        "akurasi": f"{akurasi * 100:.2f}%",
        "laporan": laporan,
        "tree_base64": tree_base64,
        "total_data": total_data,
        "n_train": n_train,
        "n_test": n_test,
        "n_approved": n_approved,
        "n_rejected": n_rejected,
        "hasil_prediksi": hasil_prediksi,
        "proba_items": proba_items,
        "input_data": input_data,
    }
    return render(request, "prediksi/index.html", context)