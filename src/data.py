"""Loading, de-duplication and splitting."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src import config


def load_uci(verbose=True):
    """Returns X (30 ternary features, int8), y (1 = phishing, 0 = legitimate)."""
    df = pd.read_csv(config.UCI_CSV)
    missing = [c for c in config.ALL_COLS + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"UCI csv is missing columns: {missing}")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)   # the UCI file contains many exact duplicates
    if verbose:
        print(f"[data] UCI rows: {n0} -> {len(df)} after exact-duplicate removal")
    X = df[config.ALL_COLS].astype(np.int8)
    y = (df[config.TARGET] == -1).astype(int).to_numpy()
    return X, y


def split(X, y, seed):
    """Stratified 60 / 20 / 20 train / validation / test."""
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return Xtr, ytr, Xva, yva, Xte, yte


def load_phiusiil():
    """Returns df with columns URL, Domain and y (1 = phishing).

    PhiUSIIL's 'label' is 1 = legitimate, 0 = phishing (per the UCI documentation);
    verify this once on your copy, then y = 1 - label.
    """
    df = pd.read_csv(config.PHIUSIIL_CSV, usecols=["URL", "Domain", "label"])
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)
    df["y"] = 1 - df["label"].astype(int)
    return df[["URL", "Domain", "y"]]
