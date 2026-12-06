"""Split data train/test. Scaling TIDAK dilakukan di sini, tapi di dalam Pipeline
(models.py) supaya scaler hanya belajar dari data train (tidak ada data leakage)."""
from sklearn.model_selection import train_test_split
from config import TEST_SIZE, RANDOM_STATE


def split_data(X, y):
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,          # proporsi tiap kelas dijaga sama di train dan test
    )
