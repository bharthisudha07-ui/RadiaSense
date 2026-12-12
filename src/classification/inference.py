"""Load a trained checkpoint and predict on one preprocessed image."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from src.classification.models import get_model


class Classifier:
    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device)
        self.labels = ck["labels"]
        self.arch, self.task = ck["arch"], ck["task"]
        n_out = 1 if self.task == "binary" else len(self.labels)
        self.model = get_model(self.arch, n_out, pretrained=False, freeze_backbone=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> Dict[str, float]:
        t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        p = torch.sigmoid(self.model(t))[0].cpu().numpy()
        if self.task == "binary":
            return {"abnormal": float(p[0])}
        return {n: float(v) for n, v in zip(self.labels, p)}
