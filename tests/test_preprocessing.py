import numpy as np
import pandas as pd
import pytest

from src.preprocessing.labels import encode_multilabel, patient_level_split, to_binary
from src.preprocessing.transforms import augment, preprocess, validate_image
from src.config import CHEST_LABELS


def _img(seed=0, size=300):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (size, size), dtype=np.uint8)


def test_preprocess_shapes_and_dtype():
    x, disp = preprocess(_img(), 224)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert disp.shape == (224, 224) and disp.dtype == np.uint8


def test_validate_rejects_blank_and_small():
    with pytest.raises(ValueError):
        validate_image(np.zeros((300, 300), np.uint8))
    with pytest.raises(ValueError):
        validate_image(np.ones((10, 10), np.uint8) * np.arange(10, dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_image(None)


def test_augment_keeps_shape():
    out = augment(_img(), np.random.default_rng(1))
    assert out.shape == (300, 300) and out.dtype == np.uint8


def test_label_encoding():
    v = encode_multilabel("Effusion|Mass", CHEST_LABELS)
    assert v.sum() == 2 and v[CHEST_LABELS.index("Mass")] == 1
    assert encode_multilabel("No Finding", CHEST_LABELS).sum() == 0
    assert encode_multilabel(float("nan"), CHEST_LABELS).sum() == 0
    assert to_binary(v) == 1


def test_patient_level_split_has_no_leakage():
    df = pd.DataFrame({"path": [f"{i}.png" for i in range(200)], "patient_id": [i // 4 for i in range(200)]})
    tr, va, te = patient_level_split(df)
    assert not (set(tr.patient_id) & set(va.patient_id))
    assert not (set(tr.patient_id) & set(te.patient_id))
    assert not (set(va.patient_id) & set(te.patient_id))
    assert len(tr) + len(va) + len(te) == len(df)
