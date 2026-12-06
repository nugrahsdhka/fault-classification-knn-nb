"""Definisi model KNN (dengan tuning) dan Gaussian Naive Bayes."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import K_RANGE, CV_FOLDS, RANDOM_STATE


def _cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def tune_knn(X_train, y_train) -> GridSearchCV:
    """KNN berbasis jarak -> fitur WAJIB di-scale (arus ratusan, tegangan di bawah 1)."""
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    grid = {
        "knn__n_neighbors": K_RANGE,
        "knn__weights": ["uniform", "distance"],
    }
    gs = GridSearchCV(pipe, grid, cv=_cv(), scoring="f1_macro", n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs


def build_nb() -> GaussianNB:
    """Gaussian NB tidak sensitif terhadap skala fitur, jadi tidak perlu scaler."""
    return GaussianNB()
