"""Semua pengaturan terpusat di sini. Ubah di file ini saja kalau mau ganti parameter."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent      # folder model/
ROOT_DIR = BASE_DIR.parent                      # folder root proyek
DATA_PATH = ROOT_DIR / "Data" / "classData.csv"
OUTPUT_DIR = BASE_DIR / "outputs"               # output model asli
EXP_OUTPUT_DIR = ROOT_DIR / "eksperimen" / "outputs"   # output eksperimen

RANDOM_STATE = 42
TEST_SIZE = 0.2          # 80% train, 20% test
CV_FOLDS = 5
K_RANGE = list(range(1, 16))   # kandidat nilai k untuk KNN

FEATURE_COLS = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]
CODE_COLS = ["G", "C", "B", "A"]
CLASS_ORDER = ["Normal", "LG", "LL", "LLG", "LLL", "LLLG"]
