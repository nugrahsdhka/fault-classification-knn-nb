"""Load CSV dan ubah kode biner G,C,B,A menjadi satu label kelas."""
import pandas as pd
from config import DATA_PATH, FEATURE_COLS, CODE_COLS

# (jumlah fasa yang terlibat A+B+C, ada ground G atau tidak) -> nama gangguan
LABEL_MAP = {
    (0, 0): "Normal",
    (1, 1): "LG",     # Line-to-Ground
    (2, 0): "LL",     # Line-to-Line
    (2, 1): "LLG",    # Double Line-to-Ground
    (3, 0): "LLL",    # Three-phase
    (3, 1): "LLLG",   # Three-phase-to-Ground
}


def make_label(df: pd.DataFrame) -> pd.Series:
    fase = df["A"] + df["B"] + df["C"]
    keys = list(zip(fase, df["G"]))
    unknown = sorted({k for k in keys if k not in LABEL_MAP})
    if unknown:
        raise ValueError(f"Kombinasi (jumlah_fasa, G) tidak dikenal: {unknown}")
    return pd.Series([LABEL_MAP[k] for k in keys], index=df.index, name="label")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[CODE_COLS + FEATURE_COLS].copy()
    df["label"] = make_label(df)
    return df


def split_xy(df: pd.DataFrame):
    return df[FEATURE_COLS], df["label"]
