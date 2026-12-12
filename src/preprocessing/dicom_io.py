"""Image loading, including DICOM handling.

DICOM files carry pixel data plus metadata (patient info, modality, windowing,
rescale slope/intercept). We (1) read pixels, (2) apply rescale + windowing,
(3) fix MONOCHROME1 inversion, (4) scale to uint8, and (5) strip identifying
metadata before anything is stored or logged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]

# Tags that identify a patient. Removed by anonymize_dicom().
PHI_TAGS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientAddress",
    "PatientTelephoneNumbers", "OtherPatientIDs", "InstitutionName",
    "ReferringPhysicianName", "AccessionNumber",
]


def load_image(path: PathLike) -> np.ndarray:
    """Load PNG/JPG/DICOM and return a 2-D uint8 grayscale array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        return load_dicom(path)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def load_dicom(path: PathLike, window: Optional[Tuple[float, float]] = None) -> np.ndarray:
    import pydicom  # imported lazily so non-DICOM use does not need it

    ds = pydicom.dcmread(str(path))
    return dicom_to_uint8(ds, window)


def dicom_to_uint8(ds, window: Optional[Tuple[float, float]] = None) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:  # multi-frame / RGB: take the first frame / channel mean
        arr = arr[0] if getattr(ds, "NumberOfFrames", 1) > 1 else arr.mean(axis=-1)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    if window is None and hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        wc, ww = ds.WindowCenter, ds.WindowWidth
        wc = float(wc[0] if hasattr(wc, "__len__") else wc)
        ww = float(ww[0] if hasattr(ww, "__len__") else ww)
        window = (wc, ww)

    arr = apply_window(arr, window)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 255 - arr  # MONOCHROME1 is displayed inverted
    return arr.astype(np.uint8)


def apply_window(arr: np.ndarray, window: Optional[Tuple[float, float]]) -> np.ndarray:
    """Apply (center, width) windowing, or min-max scale if no window is given."""
    if window is not None:
        wc, ww = window
        lo, hi = wc - ww / 2.0, wc + ww / 2.0
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return (np.clip(arr, lo, hi) - lo) / (hi - lo) * 255.0


def anonymize_dicom(ds):
    """Blank patient-identifying tags in-place and return the dataset."""
    for tag in PHI_TAGS:
        if tag in ds:
            ds.data_element(tag).value = ""
    ds.remove_private_tags()
    return ds
