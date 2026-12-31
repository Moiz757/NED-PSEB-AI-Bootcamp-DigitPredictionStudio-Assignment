"""Dataset loading and the fixed train / validation / test split."""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent
DATA_DIR = PROJECT / "data"
ARTIFACTS = PROJECT / "artifacts"
SPLIT_PATH = DATA_DIR / "splits.npz"

SEED = 42
CLASS_NAMES = [str(d) for d in range(10)]
MAX_PIXEL = 16.0  # every feature counts the "ink" pixels in a 4x4 block: 0..16


def make_split_indices(labels, seed=SEED):
    """Stratified 70 / 15 / 15 split. Returns three disjoint index arrays."""
    everything = np.arange(len(labels))
    train, holdout = train_test_split(
        everything, test_size=0.30, random_state=seed, stratify=labels
    )
    val, test = train_test_split(
        holdout, test_size=0.50, random_state=seed, stratify=labels[holdout]
    )
    return np.sort(train), np.sort(val), np.sort(test)


def prepare_data():
    """Build the split and save it to data/, so every script uses the same rows."""
    digits = load_digits()
    features = digits.data.astype(np.float32)
    labels = digits.target.astype(np.int64)
    train, val, test = make_split_indices(labels)
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(
        SPLIT_PATH, features=features, labels=labels, train=train, val=val, test=test
    )


def load_split(name):
    """Return (raw 0..16 features, labels, dataset row numbers) for one split.

    Each caller asks for one split by name. Only evaluate.py asks for "test".
    """
    if name not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {name}")
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"{SPLIT_PATH} is missing. Run: python train.py")
    with np.load(SPLIT_PATH) as saved:
        rows = saved[name]
        return saved["features"][rows], saved["labels"][rows], rows
