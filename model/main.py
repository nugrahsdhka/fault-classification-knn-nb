"""Entry point. Jalankan dari root: py .\\model\\main.py
Alur: load -> EDA -> split -> tuning KNN -> train NB -> evaluasi -> bandingkan."""
import pandas as pd
from config import OUTPUT_DIR
from data_loader import load_data, split_xy
from preprocess import split_data
from models import tune_knn, build_nb
from evaluate import (evaluate_model, plot_k_curve, cross_val_compare,
                      plot_class_distribution)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. Load + EDA singkat
    df = load_data()
    print("shape:", df.shape)
    print(df.head())
    print("\nMissing value per kolom:\n", df.isna().sum())
    print("\nBaris duplikat:", df.duplicated().sum())
    print("\nDistribusi kelas:\n", df["label"].value_counts())
    X, y = split_xy(df)
    plot_class_distribution(y)

    # 2. Split
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    # 3. Model
    gs = tune_knn(X_train, y_train)
    print("\nParameter KNN terbaik:", gs.best_params_, "| F1-macro CV:", round(gs.best_score_, 4))
    plot_k_curve(gs)
    knn = gs.best_estimator_

    nb = build_nb().fit(X_train, y_train)

    # 4. Evaluasi di data test
    results = [evaluate_model("KNN", knn, X_test, y_test),
               evaluate_model("NaiveBayes", nb, X_test, y_test)]
    summary = pd.DataFrame(results)
    print("\n===== Ringkasan (test set) =====")
    print(summary.round(4).to_string(index=False))
    summary.to_csv(OUTPUT_DIR / "summary_test.csv", index=False)

    # 5. Cross-validation
    cv_df = cross_val_compare({"KNN": knn, "NaiveBayes": build_nb()}, X_train, y_train)
    cv_df.to_csv(OUTPUT_DIR / "summary_cv.csv", index=False)

    print(f"\nSelesai. Grafik dan CSV tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
