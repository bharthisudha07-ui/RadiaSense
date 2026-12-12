"""Grad-CAM: Gradient-weighted Class Activation Mapping.

1. Forward pass; hook the activations A^k of the last conv layer.
2. Backward from the target class score y^c; hook gradients dy^c/dA^k.
3. Channel weights  a_k = global-average-pool(gradients over H,W).
4. Heatmap = ReLU( sum_k a_k * A^k ), normalized to [0,1], upsampled to the image.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model, self.layer = model.eval(), target_layer
        self.acts: Optional[torch.Tensor] = None
        self.grads: Optional[torch.Tensor] = None
        self._h1 = target_layer.register_forward_hook(self._fwd)
        self._h2 = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _i, out):
        self.acts = out.detach()

    def _bwd(self, _m, _gi, go):
        self.grads = go[0].detach()

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def __call__(self, x: torch.Tensor, class_idx: int = 0) -> np.ndarray:
        """x: 1x3xHxW. Returns heatmap HxW float in [0,1] at input resolution."""
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[0, class_idx]
        score.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)          # a_k
        cam = torch.relu((weights * self.acts).sum(dim=1))[0]         # HxW
        cam = cam.cpu().numpy()
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        return cv2.resize(cam, (x.shape[3], x.shape[2]))


def overlay_heatmap(gray_img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a JET colormap heatmap onto a uint8 grayscale image -> RGB uint8."""
    cam = cv2.resize(cam, (gray_img.shape[1], gray_img.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)


def top_region(cam: np.ndarray, threshold: float = 0.6) -> dict:
    """Describe where the heatmap is strongest (used by report generation)."""
    h, w = cam.shape
    ys, xs = np.where(cam >= threshold)
    if len(xs) == 0:
        return {"area_fraction": 0.0, "location": "no focal region"}
    cx, cy = xs.mean() / w, ys.mean() / h
    horiz = "left image side" if cx < 0.4 else "right image side" if cx > 0.6 else "central"
    vert = "upper" if cy < 0.4 else "lower" if cy > 0.6 else "mid"
    return {"area_fraction": float(len(xs) / (h * w)), "location": f"{vert} {horiz}"}
