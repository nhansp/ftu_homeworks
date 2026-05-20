"""Error analysis utilities, confusion matrix, qualitative errors, length plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import SENTIMENT_NAMES
from .metrics import conf_matrix


def plot_confusion_matrix(y_true, y_pred, savepath: str | Path, title: str = "") -> Path:
    """Save a labelled 3 by 3 confusion matrix heatmap."""
    cm = conf_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    names = [SENTIMENT_NAMES[i] for i in SENTIMENT_NAMES]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    Path(savepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(savepath, dpi=140)
    plt.close(fig)
    return Path(savepath)


def confident_errors(
    texts: list[str],
    y_true: list[int],
    y_pred: list[int],
    probs: np.ndarray,
    n: int = 30,
) -> pd.DataFrame:
    """Top n most confident misclassifications, sorted by predicted probability descending."""
    y_true_a = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred)
    pred_prob = probs[np.arange(len(y_pred_a)), y_pred_a]
    wrong = y_true_a != y_pred_a
    rows = []
    for idx in np.where(wrong)[0]:
        rows.append(
            {
                "text": texts[idx],
                "true": SENTIMENT_NAMES[int(y_true_a[idx])],
                "pred": SENTIMENT_NAMES[int(y_pred_a[idx])],
                "pred_prob": float(pred_prob[idx]),
            }
        )
    df = pd.DataFrame(rows).sort_values("pred_prob", ascending=False).head(n).reset_index(drop=True)
    return df


def length_buckets(text: str) -> str:
    n = len(text.split())
    if n <= 5:
        return "1-5"
    if n <= 10:
        return "6-10"
    if n <= 15:
        return "11-15"
    if n <= 20:
        return "16-20"
    return "21+"


def f1_by_length(texts: list[str], y_true, y_pred) -> pd.DataFrame:
    """Macro F1 of sentiment per sentence length bucket."""
    from sklearn.metrics import f1_score

    buckets = [length_buckets(t) for t in texts]
    df = pd.DataFrame({"bucket": buckets, "y_true": y_true, "y_pred": y_pred})
    order = ["1-5", "6-10", "11-15", "16-20", "21+"]
    rows = []
    for b in order:
        sub = df[df["bucket"] == b]
        if sub.empty:
            continue
        rows.append(
            {
                "bucket": b,
                "n": len(sub),
                "macro_f1": f1_score(sub["y_true"], sub["y_pred"], average="macro", zero_division=0),
                "accuracy": (sub["y_true"] == sub["y_pred"]).mean(),
            }
        )
    return pd.DataFrame(rows)


def plot_f1_by_length(length_df: pd.DataFrame, savepath: str | Path, title: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(length_df["bucket"], length_df["macro_f1"], color="#4682b4")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Sentence length (words)")
    if title:
        ax.set_title(title)
    for x, v, n in zip(length_df["bucket"], length_df["macro_f1"], length_df["n"]):
        ax.text(x, v + 0.01, f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    Path(savepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(savepath, dpi=140)
    plt.close(fig)
    return Path(savepath)


def per_class_markdown(report_dict: dict) -> str:
    """Render sklearn classification_report (output_dict=True) as a markdown table."""
    lines = [
        "| Class | Precision | Recall | F1 score | Support |",
        "|---|---|---|---|---|",
    ]
    for name in ("negative", "neutral", "positive"):
        r = report_dict[name]
        lines.append(
            f"| {name} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1-score']:.4f} | {int(r['support'])} |"
        )
    for agg in ("macro avg", "weighted avg"):
        r = report_dict[agg]
        lines.append(
            f"| {agg} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1-score']:.4f} | {int(r['support'])} |"
        )
    return "\n".join(lines)


def summary_table_markdown(experiments: dict) -> str:
    """experiments is a dict mapping name to summary dict produced by train_one.

    Returns a markdown table summarising the four runs.
    """
    lines = [
        "| Model | Acc | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in experiments.items():
        t = s["test"]
        lines.append(
            f"| {name} | {t['test_accuracy']:.4f} | {t['test_macro_f1']:.4f} | "
            f"{t['test_weighted_f1']:.4f} | {t['test_negative_f1']:.4f} | "
            f"{t['test_neutral_f1']:.4f} | {t['test_positive_f1']:.4f} |"
        )
    return "\n".join(lines)
