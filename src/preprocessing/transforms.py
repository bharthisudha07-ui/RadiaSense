"""Step-by-step preprocessing: validate -> denoise -> enhance -> resize -> normalize.

Pure numpy/OpenCV so it also runs in AWS Lambda without PyTorch.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def validate_image(img: np.ndarray, min_side: int = 32) -> None:
    """Reject missing / corrupt / blank images (invalid-data handling)."""
    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("Image is missing or not a numpy array.")
    if img.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale image, got shape {img.shape}.")
    if min(img.shape) < min_side:
        raise ValueError(f"Image too small: {img.shape}.")
    if not np.isfinite(img.astype(np.float32)).all():
        raise ValueError("Image contains NaN/Inf values.")
    if img.max() == img.min():
        raise ValueError("Image is blank (constant intensity).")


def denoise(img: np.ndarray, method: str = "median", ksize: int = 3) -> np.ndarray:
    """Noise reduction. Median suits salt-and-pepper noise; Gaussian suits blur."""
    if method == "median":
        return cv2.medianBlur(img, ksize)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(img, None, h=10)
    raise ValueError(f"Unknown denoise method: {method}")


def enhance_contrast(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: local contrast enhancement without over-amplifying noise."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(img)


def resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def normalize(img: np.ndarray, imagenet: bool = True) -> np.ndarray:
    """uint8 HxW -> float32 3xHxW. ImageNet stats because backbones are pretrained."""
    x = img.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)  # replicate to 3 channels for pretrained nets
    if imagenet:
        x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return x.astype(np.float32)


def preprocess(img: np.ndarray, size: int = 224, denoise_method: str = "median",
               clahe: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Full pipeline. Returns (model_input 3xHxW float32, display_image HxW uint8)."""
    validate_image(img)
    img = denoise(img, denoise_method)
    if clahe:
        img = enhance_contrast(img)
    img = resize(img, size)
    return normalize(img), img


# ---------- Data augmentation (training only) ----------
def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild, anatomically plausible augmentations for uint8 HxW images.

    No horizontal flips on chest X-rays by default: flipping moves the heart to
    the wrong side (dextrocardia) and corrupts laterality-dependent labels.
    """
    h, w = img.shape
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.05, 0.05, size=2) * (w, h)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    alpha, beta = rng.uniform(0.9, 1.1), rng.uniform(-10, 10)  # brightness/contrast
    return np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
