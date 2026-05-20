"""CPU only smoke tests for the non trainable modules.

Verifies the parts of the pipeline that do not need a GPU.
    dataset loading
    preprocessing, with pyvi fallback OK
    focal loss and class weights numerics
    metrics computation
    analysis utilities, confusion matrix, length buckets
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    confident_errors,
    f1_by_length,
    per_class_markdown,
)
from src.data import SENTIMENT_NAMES, label_distribution, load_corpus  # noqa: E402
from src.losses import FocalLoss, compute_class_weights  # noqa: E402
from src.metrics import compute_metrics, full_classification_report  # noqa: E402
from src.preprocess import normalize  # noqa: E402


def test_data():
    splits = load_corpus(ROOT / "data" / "vsfc")
    assert len(splits.train) == 11426, f"train size {len(splits.train)}"
    assert len(splits.dev) == 1583, f"dev size {len(splits.dev)}"
    assert len(splits.test) == 3166, f"test size {len(splits.test)}"
    assert set(splits.train["label"].unique()) <= set(SENTIMENT_NAMES)
    dist = label_distribution(splits.train)
    print("Train distribution.")
    print(dist.to_string(index=False))
    return splits


def test_preprocess():
    assert normalize("  Hello   WORLD ") == "hello world"
    assert normalize("Giáo viên DẠY rất hay") == "giáo viên dạy rất hay"
    print("preprocess OK")


def test_class_weights():
    weights = compute_class_weights([0] * 100 + [1] * 5 + [2] * 100, num_classes=3)
    assert weights.shape == (3,)
    assert abs(weights.mean().item() - 1.0) < 1e-5
    assert weights[1].item() > weights[0].item()
    assert weights[1].item() > weights[2].item()
    print(f"class_weights {weights.tolist()}, neutral weight is highest")


def test_focal_loss():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    target = torch.tensor([0, 1, 0])
    fl = FocalLoss(gamma=2.0)
    ce_loss = torch.nn.functional.cross_entropy(logits, target).item()
    fl_loss = fl(logits, target).item()
    assert fl_loss > 0
    print(f"focal_loss gamma 2 equals {fl_loss:.4f}, vanilla CE is {ce_loss:.4f}")

    fl0 = FocalLoss(gamma=0.0)
    fl0_loss = fl0(logits, target).item()
    assert abs(fl0_loss - ce_loss) < 1e-5, f"focal gamma 0 not equal to CE, {fl0_loss} vs {ce_loss}"
    print("focal gamma 0 matches CE")

    alpha = compute_class_weights([0] * 100 + [1] * 5 + [2] * 100, num_classes=3)
    fl_a = FocalLoss(gamma=2.0, alpha=alpha)
    val = fl_a(logits, target).item()
    assert val > 0
    print(f"focal_loss with alpha equals {val:.4f}")


def test_metrics():
    logits = np.array([
        [3, 0, 0],
        [3, 0, 0],
        [0, 3, 0],
        [0, 0, 3],
        [0, 0, 3],
        [0, 3, 0],
    ], dtype=np.float32)
    labels = np.array([0, 0, 1, 2, 2, 0])
    m = compute_metrics((logits, labels))
    assert abs(m["accuracy"] - 5 / 6) < 1e-6
    print(f"metrics acc {m['accuracy']:.4f}, macro_f1 {m['macro_f1']:.4f}")
    rep = full_classification_report(labels, np.argmax(logits, axis=-1))
    print(per_class_markdown(rep))


def test_analysis():
    texts = ["a b", "a b c d e f g", "a b c d e f g h i j k", "a"]
    y_true = [0, 1, 2, 0]
    y_pred = [0, 2, 1, 1]
    probs = np.array([[0.7, 0.2, 0.1],
                      [0.1, 0.2, 0.7],
                      [0.3, 0.6, 0.1],
                      [0.4, 0.5, 0.1]])
    errs = confident_errors(texts, y_true, y_pred, probs, n=10)
    assert len(errs) == 3
    print("confident_errors.")
    print(errs.to_string(index=False))
    length_df = f1_by_length(texts, y_true, y_pred)
    print("length analysis.")
    print(length_df.to_string(index=False))


if __name__ == "__main__":
    print("== data =="); test_data()
    print("\n== preprocess =="); test_preprocess()
    print("\n== losses =="); test_class_weights(); test_focal_loss()
    print("\n== metrics =="); test_metrics()
    print("\n== analysis =="); test_analysis()
    print("\nAll smoke tests passed.")
