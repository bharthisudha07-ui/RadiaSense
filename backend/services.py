"""Inference services. Models are loaded lazily; if a checkpoint is missing the
endpoint returns HTTP 503 instead of fabricating results."""
from __future__ import annotations

import base64
import io
import os
import uuid
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from src.config import MODELS_DIR
from src.preprocessing.dicom_io import load_image
from src.preprocessing.transforms import preprocess

STORE = Path(os.getenv("RADIASENSE_STORE", "outputs/uploads"))
STORE.mkdir(parents=True, exist_ok=True)

_classifier = None
_segmenter = None


class ModelNotAvailable(RuntimeError):
    pass


def save_upload(data: bytes, filename: str) -> str:
    image_id = uuid.uuid4().hex[:12]
    suffix = Path(filename).suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}:
        raise ValueError(f"Unsupported file type: {suffix}")
    (STORE / f"{image_id}{suffix}").write_bytes(data)
    return image_id


def find_upload(image_id: str) -> Path:
    for p in STORE.glob(f"{image_id}.*"):
        return p
    raise FileNotFoundError(image_id)


def load_and_preprocess(image_id: str, size: int = 224):
    gray = load_image(find_upload(image_id))
    x, disp = preprocess(gray, size)
    return x, disp


def get_classifier():
    global _classifier
    if _classifier is None:
        ck = Path(os.getenv("CLASSIFIER_CKPT", MODELS_DIR / "resnet50_multilabel.pt"))
        if not ck.exists():
            raise ModelNotAvailable(f"Classifier checkpoint not found: {ck}. Train one first.")
        from src.classification.inference import Classifier
        _classifier = Classifier(ck)
    return _classifier


def get_segmenter():
    global _segmenter
    if _segmenter is None:
        ck = Path(os.getenv("SEGMENTER_CKPT", MODELS_DIR / "maskrcnn.pt"))
        if not ck.exists():
            raise ModelNotAvailable(f"Segmentation checkpoint not found: {ck}. Train one first.")
        import torch
        from src.segmentation.mask_rcnn import build_maskrcnn
        m = build_maskrcnn(num_classes=2, pretrained=False)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        _segmenter = m
    return _segmenter


def png_b64(rgb_or_gray: np.ndarray) -> str:
    img = rgb_or_gray
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()
