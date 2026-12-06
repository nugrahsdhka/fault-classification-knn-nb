"""Eksperimen validasi & evaluasi (jalankan dari root: py .\\eksperimen\\experiments.py).
Tiap fungsi = 1 eksperimen = 1 pertanyaan yang jawabannya masuk bab pembahasan laporan."""
import sys
from pathlib import Path

# kode model ada di folder ../model, tambahkan ke path agar bisa di-import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from config import CLASS_ORDER, FEATURE_COLS, EXP_OUTPUT_DIR, RANDOM_STATE, TEST_SIZE
from data_loader import load_data, split_xy
from models import build_nb, tune_knn
from preprocess import split_data


def score(exp, name, setting, model, Xtr, Xte, ytr, yte) -> dict:
    """Latih model lalu kembalikan metrik ringkas (termasuk F1 khusus LLL & LLLG)."""
    pred = clone(model).fit(Xtr, ytr).predict(Xte)
    f1 = dict(zip(CLASS_ORDER, f1_score(yte, pred, labels=CLASS_ORDER, average=None, zero_division=0)))
    return {"eksperimen": exp, "model": name, "setting": setting,
            "accuracy": accuracy_score(yte, pred),
            "f1_macro": f1_score(yte, pred, average="macro", zero_division=0),
            "f1_LLL": f1["LLL"], "f1_LLLG": f1["LLLG"]}


# ---------- Eksperimen 1: baseline ----------
def exp_baseline(knn, Xtr, Xte, ytr, yte):
    """Apakah model kita jauh lebih baik dari tebakan asal?"""
    return [
        score("1.Baseline", "Dummy", "selalu kelas terbanyak",
              DummyClassifier(strategy="most_frequent"), Xtr, Xte, ytr, yte),
        score("1.Baseline", "Dummy", "tebak acak sesuai proporsi",
              DummyClassifier(strategy="stratified", random_state=RANDOM_STATE), Xtr, Xte, ytr, yte),
        score("1.Baseline", "KNN", "model kita", knn, Xtr, Xte, ytr, yte),
        score("1.Baseline", "NaiveBayes", "model kita", build_nb(), Xtr, Xte, ytr, yte),
    ]


# ---------- Eksperimen 2: split acak vs split berbasis blok ----------
def block_split(df):
    """Per kelas: 80% baris pertama (urutan asli) -> train, sisanya -> test. Tanpa diacak."""
    tr, te = [], []
    for _, g in df.groupby("label"):
        n = int(len(g) * (1 - TEST_SIZE))
        tr += list(g.index[:n]); te += list(g.index[n:])
    return df.loc[tr], df.loc[te]


def exp_split(df, knn, Xtr, Xte, ytr, yte):
    """Apakah akurasi turun kalau tetangga 'satu skenario simulasi' tidak ikut di train?"""
    rows = [score("2.Split", "KNN", "acak (stratified)", knn, Xtr, Xte, ytr, yte),
            score("2.Split", "NaiveBayes", "acak (stratified)", build_nb(), Xtr, Xte, ytr, yte)]
    tr, te = block_split(df)
    Xb_tr, yb_tr = split_xy(tr); Xb_te, yb_te = split_xy(te)
    rows += [score("2.Split", "KNN", "berbasis blok", knn, Xb_tr, Xb_te, yb_tr, yb_te),
             score("2.Split", "NaiveBayes", "berbasis blok", build_nb(), Xb_tr, Xb_te, yb_tr, yb_te)]
    return rows


# ---------- Eksperimen 3: bedah LLL vs LLLG ----------
def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["sum_I"] = X["Ia"] + X["Ib"] + X["Ic"]       # ~ arus urutan nol (arus ke tanah)
    X["sum_V"] = X["Va"] + X["Vb"] + X["Vc"]
    X["max_abs_I"] = X[["Ia", "Ib", "Ic"]].abs().max(axis=1)
    X["max_abs_V"] = X[["Va", "Vb", "Vc"]].abs().max(axis=1)
    return X


def exp_error_analysis(df):
    """Apa beda LLL dan LLLG secara fisik? Kalau |sum_I| kedua kelas sama-sama ~0, fitur kita tak bisa memisahkan."""
    sub = df[df["label"].isin(["LLL", "LLLG"])]
    feat = add_features(sub[FEATURE_COLS])
    feat["abs_sum_I"] = feat["sum_I"].abs()
    feat["abs_sum_V"] = feat["sum_V"].abs()
    feat["label"] = sub["label"]
    stats = feat.groupby("label").agg(["mean", "std", "max"]).T
    print("\n===== Eksperimen 3: statistik LLL vs LLLG =====")
    print(stats.round(4).to_string())
    stats.to_csv(EXP_OUTPUT_DIR / "exp3_lll_vs_lllg.csv")


# ---------- Eksperimen 4: scaling vs tanpa scaling ----------
def exp_scaling(gs, Xtr, Xte, ytr, yte):
    """Kenapa KNN butuh scaling? (arus ratusan vs tegangan < 1)"""
    k = gs.best_params_["knn__n_neighbors"]; w = gs.best_params_["knn__weights"]
    unscaled = KNeighborsClassifier(n_neighbors=k, weights=w)
    return [score("4.Scaling", "KNN", "dengan scaling", gs.best_estimator_, Xtr, Xte, ytr, yte),
            score("4.Scaling", "KNN", "tanpa scaling", unscaled, Xtr, Xte, ytr, yte)]


# ---------- Eksperimen 5: histogram fitur per kelas ----------
def exp_histogram(df):
    """Apakah asumsi Gaussian pada Naive Bayes masuk akal? Lihat bentuk distribusi tiap fitur."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), FEATURE_COLS):
        for lab in CLASS_ORDER:
            ax.hist(df.loc[df["label"] == lab, col], bins=40, alpha=0.4, density=True, label=lab)
        ax.set_title(col)
    axes[0, 0].legend()
    fig.suptitle("Distribusi fitur per kelas")
    fig.tight_layout()
    fig.savefig(EXP_OUTPUT_DIR / "exp5_histogram_fitur.png", dpi=150)
    plt.close(fig)


# ---------- Eksperimen 6: fitur turunan ----------
def exp_features(knn, Xtr, Xte, ytr, yte):
    """Apakah fitur turunan memperbaiki LLL/LLLG?"""
    Xtr_d, Xte_d = add_features(Xtr), add_features(Xte)
    return [score("6.Fitur", "KNN", "6 fitur asli", knn, Xtr, Xte, ytr, yte),
            score("6.Fitur", "KNN", "+ fitur turunan", knn, Xtr_d, Xte_d, ytr, yte),
            score("6.Fitur", "NaiveBayes", "6 fitur asli", build_nb(), Xtr, Xte, ytr, yte),
            score("6.Fitur", "NaiveBayes", "+ fitur turunan", build_nb(), Xtr_d, Xte_d, ytr, yte)]


def main():
    EXP_OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_data()
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = split_data(X, y)

    print("Tuning KNN (parameter dipakai ulang di semua eksperimen)...")
    gs = tune_knn(Xtr, ytr)
    knn = gs.best_estimator_
    print("Parameter terbaik:", gs.best_params_)

    rows = []
    rows += exp_baseline(knn, Xtr, Xte, ytr, yte)
    rows += exp_split(df, knn, Xtr, Xte, ytr, yte)
    exp_error_analysis(df)
    rows += exp_scaling(gs, Xtr, Xte, ytr, yte)
    exp_histogram(df)
    rows += exp_features(knn, Xtr, Xte, ytr, yte)

    res = pd.DataFrame(rows)
    print("\n===== Ringkasan semua eksperimen (test set) =====")
    print(res.round(4).to_string(index=False))
    res.to_csv(EXP_OUTPUT_DIR / "experiments_summary.csv", index=False)
    print(f"\nSelesai. Hasil tersimpan di: {EXP_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
