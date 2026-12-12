"""PyTorch Dataset wrappers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .dicom_io import load_image
from .transforms import augment, preprocess


class XRayDataset(Dataset):
    """Reads a CSV/DataFrame with columns: path, labels (multi-hot list or int)."""

    def __init__(self, df: pd.DataFrame, labels: np.ndarray, size: int = 224,
                 train: bool = False, seed: int = 42):
        assert len(df) == len(labels)
        self.paths = df["path"].tolist()
        self.labels = labels
        self.size, self.train = size, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_image(self.paths[i])
        if self.train:
            img = augment(img, self.rng)
        x, _ = preprocess(img, self.size)
        y = torch.as_tensor(self.labels[i])
        return torch.from_numpy(x), y
