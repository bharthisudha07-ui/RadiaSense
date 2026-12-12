"""Central configuration for RadiaSense."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# The 14 pathology labels of NIH ChestX-ray14 (multi-label); "No Finding" is
# represented by an all-zero vector.
CHEST_LABELS: List[str] = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]

# Brain Tumor MRI Dataset classes
MRI_LABELS: List[str] = ["glioma", "meningioma", "notumor", "pituitary"]

DISCLAIMER = (
    "RadiaSense is an educational and research prototype. It has no regulatory "
    "approval and no clinical validation. It must not be used for diagnosis or "
    "treatment decisions. All output requires review by a qualified radiologist."
)


@dataclass
class Config:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    lr: float = 1e-4
    epochs_binary: int = 15
    epochs_multilabel: int = 20
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    # Project targets (NOT guaranteed results)
    target_val_accuracy: tuple = (0.85, 0.90)
    target_bleu4: float = 0.41
    target_dice: float = 0.95
    chest_labels: List[str] = field(default_factory=lambda: list(CHEST_LABELS))
    mri_labels: List[str] = field(default_factory=lambda: list(MRI_LABELS))


CFG = Config()
