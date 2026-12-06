"""Evaluasi: metrik, confusion matrix, kurva k, cross-validation, analisis error."""
import matplotlib
matplotlib.use("Agg")   # simpan ke file, tidak membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate
from config import CLASS_ORDER, CV_FOLDS, OUTPUT_DIR, RANDOM_STATE


def evaluate_model(name, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, labels=CLASS_ORDER, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_ORDER).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"cm_{name.lower()}.png", dpi=150)
    plt.close(fig)

    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    _log_top_errors(name, cm)
    return {"model": name, "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": p, "recall_macro": r, "f1_macro": f1}


def _log_top_errors(name, cm):
    """Cetak pasangan kelas yang paling sering tertukar (bahan analisis error di laporan)."""
    errs = [(CLASS_ORDER[i], CLASS_ORDER[j], int(cm[i, j]))
            for i in range(len(CLASS_ORDER)) for j in range(len(CLASS_ORDER))
            if i != j and cm[i, j] > 0]
    errs.sort(key=lambda t: -t[2])
    print(f"Kesalahan terbanyak {name} (asli -> prediksi, jumlah):")
    for a, b, n in errs[:5] or [("-", "-", 0)]:
        print(f"  {a} -> {b}: {n}")


def plot_k_curve(grid_search):
    """Grafik F1-macro (CV) terhadap nilai k, untuk tiap jenis weights."""
    res = pd.DataFrame(grid_search.cv_results_)
    fig, ax = plt.subplots(figsize=(7, 4))
    for w, g in res.groupby("param_knn__weights"):
        g = g.sort_values("param_knn__n_neighbors")
        ax.plot(g["param_knn__n_neighbors"], g["mean_test_score"], marker="o", label=w)
    ax.set_xlabel("k"); ax.set_ylabel("F1-macro (CV)")
    ax.set_title("Pengaruh nilai k pada KNN"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "knn_k_curve.png", dpi=150)
    plt.close(fig)


def cross_val_compare(models: dict, X, y) -> pd.DataFrame:
    """Cross-validation pada data train untuk membandingkan model secara lebih stabil."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, m in models.items():
        s = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
        rows.append({"model": name,
                     "acc_mean": s["test_accuracy"].mean(), "acc_std": s["test_accuracy"].std(),
                     "f1_mean": s["test_f1_macro"].mean(), "f1_std": s["test_f1_macro"].std()})
    df = pd.DataFrame(rows)
    print("\n===== Cross-validation (train set) =====")
    print(df.round(4).to_string(index=False))
    return df


def plot_class_distribution(y):
    counts = y.value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title("Distribusi kelas"); ax.set_ylabel("Jumlah sampel")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)
