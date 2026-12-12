"""Label encoding and dataset splitting."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


def encode_multilabel(finding_str: str, label_names: Sequence[str], sep: str = "|") -> np.ndarray:
    """'Effusion|Mass' -> multi-hot vector. 'No Finding' / empty -> all zeros."""
    vec = np.zeros(len(label_names), dtype=np.float32)
    if not isinstance(finding_str, str) or not finding_str.strip():
        return vec  # missing label -> treated as no finding; log upstream if needed
    for name in finding_str.split(sep):
        name = name.strip()
        if name in label_names:
            vec[list(label_names).index(name)] = 1.0
    return vec


def to_binary(vec: np.ndarray) -> int:
    """normal (0) vs abnormal (1): any positive pathology -> abnormal."""
    return int(vec.sum() > 0)


def encode_multiclass(label: str, class_names: Sequence[str]) -> int:
    return list(class_names).index(label)


def clean_dataframe(df: pd.DataFrame, path_col: str = "path") -> pd.DataFrame:
    """Drop rows with missing paths and duplicate images."""
    n0 = len(df)
    df = df.dropna(subset=[path_col]).drop_duplicates(subset=[path_col]).reset_index(drop=True)
    print(f"[clean] kept {len(df)}/{n0} rows")
    return df


def patient_level_split(df: pd.DataFrame, patient_col: str = "patient_id",
                        val_fraction: float = 0.15, test_fraction: float = 0.15,
                        seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by PATIENT, not by image, so one patient never appears in two splits.

    Splitting by image leaks near-identical follow-up scans into the test set and
    inflates every metric.
    """
    rng = np.random.default_rng(seed)
    patients = df[patient_col].unique()
    rng.shuffle(patients)
    n = len(patients)
    n_test, n_val = int(n * test_fraction), int(n * val_fraction)
    test_p = set(patients[:n_test])
    val_p = set(patients[n_test:n_test + n_val])
    test = df[df[patient_col].isin(test_p)]
    val = df[df[patient_col].isin(val_p)]
    train = df[~df[patient_col].isin(test_p | val_p)]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
