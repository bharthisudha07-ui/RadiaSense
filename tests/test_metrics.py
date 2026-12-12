import numpy as np

from src.classification.evaluate import binary_confusion, binary_metrics, multilabel_metrics
from src.report_generation.bleu import corpus_bleu4
from src.report_generation.templates import build_report, report_to_text
from src.report_generation.vocab import Vocab, tokenize
from src.segmentation.metrics import dice_coefficient, iou


def test_dice_and_iou():
    a = np.zeros((10, 10)); a[:5] = 1
    assert dice_coefficient(a, a) > 0.999
    assert dice_coefficient(a, 1 - a) < 1e-3
    b = np.zeros((10, 10)); b[:, :5] = 1
    assert abs(dice_coefficient(a, b) - 0.5) < 1e-3
    assert abs(iou(a, b) - 1 / 3) < 1e-3


def test_binary_metrics_perfect_and_confusion():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics(y, p)
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0
    assert binary_confusion(y, p).tolist() == [[2, 0], [0, 2]]


def test_multilabel_skips_single_class_columns():
    y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]]); p = np.array([[.9, .1], [.1, .2], [.8, .1], [.2, .3]])
    m = multilabel_metrics(y, p, ["A", "B"])
    assert "A" in m["per_class_auc"] and "B" not in m["per_class_auc"]


def test_bleu4():
    ref = [tokenize("no acute cardiopulmonary abnormality is seen in the chest")]
    assert corpus_bleu4(ref, ref) > 0.99
    assert corpus_bleu4(ref, [tokenize("completely different words here now ok yes no")]) == 0.0


def test_vocab_roundtrip():
    v = Vocab(min_freq=1).build(["pleural effusion present", "no effusion"])
    assert v.decode(v.encode("pleural effusion")) == "pleural effusion"


def test_report_contains_disclaimer_and_flags():
    r = build_report("chest_xray", {"Effusion": 0.91, "Mass": 0.2})
    assert "Effusion".lower() in r["impression"].lower() and "Mass" not in r["findings"]
    assert "no regulatory approval" in r["disclaimer"]
    assert "DISCLAIMER" in report_to_text(r)
    empty = build_report("mri", {"X": 0.1})
    assert "No abnormality" in empty["findings"]
