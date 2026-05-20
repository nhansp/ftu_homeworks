"""Evaluation metrics for Vietnamese sentiment classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .data import SENTIMENT_NAMES


def _ensure_predictions(eval_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Accept either a HuggingFace EvalPrediction or a (logits, labels) tuple."""
    if hasattr(eval_pred, "predictions") and hasattr(eval_pred, "label_ids"):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return preds, np.asarray(labels)


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """HuggingFace Trainer ``compute_metrics`` callback.

    Returns a flat dict with macro and weighted precision, recall, F1, plus per class F1.
    """
    preds, labels = _ensure_predictions(eval_pred)
    out: dict[str, float] = {"accuracy": accuracy_score(labels, preds)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            labels, preds, average=avg, zero_division=0
        )
        out[f"{avg}_precision"] = p
        out[f"{avg}_recall"] = r
        out[f"{avg}_f1"] = f
    p, r, f, s = precision_recall_fscore_support(
        labels, preds, labels=list(SENTIMENT_NAMES), zero_division=0
    )
    for i, name in SENTIMENT_NAMES.items():
        out[f"{name}_precision"] = p[i]
        out[f"{name}_recall"] = r[i]
        out[f"{name}_f1"] = f[i]
        out[f"{name}_support"] = int(s[i])
    return out


def full_classification_report(y_true, y_pred) -> dict:
    """Return sklearn's full per class report as a dict."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(SENTIMENT_NAMES),
        target_names=[SENTIMENT_NAMES[i] for i in SENTIMENT_NAMES],
        zero_division=0,
        output_dict=True,
    )


def conf_matrix(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(SENTIMENT_NAMES))
