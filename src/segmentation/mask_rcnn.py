"""Mask R-CNN for localizing and segmenting abnormal regions.

Ground-truth masks/boxes are required for training. Note: NIH ChestX-ray14 ships
only a small set of bounding boxes (BBox_List_2017.csv), not pixel masks. For
pixel-level training use a dataset that provides masks, or derive coarse masks
from boxes (weak supervision) and say so when reporting results.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


def build_maskrcnn(num_classes: int, pretrained: bool = True):
    """num_classes includes background (index 0)."""
    model = maskrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, num_classes)
    return model


@torch.no_grad()
def segment(model, gray_uint8: np.ndarray, score_thresh: float = 0.5, device: str = "cpu") -> Dict:
    """Run inference on a uint8 HxW image.

    Returns {'mask': HxW uint8 union mask, 'boxes': [...], 'scores': [...], 'labels': [...]}.
    """
    model.eval().to(device)
    x = torch.from_numpy(gray_uint8).float().div(255).unsqueeze(0).repeat(3, 1, 1).to(device)
    out = model([x])[0]
    keep = out["scores"] >= score_thresh
    masks = (out["masks"][keep, 0] > 0.5).cpu().numpy()
    union = masks.any(axis=0).astype(np.uint8) if len(masks) else np.zeros(gray_uint8.shape, np.uint8)
    return {
        "mask": union,
        "boxes": out["boxes"][keep].cpu().numpy().tolist(),
        "scores": out["scores"][keep].cpu().numpy().tolist(),
        "labels": out["labels"][keep].cpu().numpy().tolist(),
    }


def overlay_mask(gray_img: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha: float = 0.4) -> np.ndarray:
    import cv2
    rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    if mask.shape != gray_img.shape:
        mask = cv2.resize(mask, (gray_img.shape[1], gray_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    colored = rgb.copy()
    colored[mask.astype(bool)] = color
    return cv2.addWeighted(rgb, 1 - alpha, colored, alpha, 0)
