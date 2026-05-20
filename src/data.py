"""Vietnamese student feedback corpus loading.

The corpus is delivered as three line aligned files per split.
    sents.txt        one Vietnamese sentence per line, already partly normalised.
    sentiments.txt   one integer label per line, 0 for negative, 1 for neutral, 2 for positive.
    topics.txt       one integer label per line, 0 to 3, unused here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SENTIMENT_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
NUM_LABELS = 3


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame


def _read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def load_split(split_dir: Path) -> pd.DataFrame:
    """Read one split directory into a DataFrame with columns ``text`` and ``label``."""
    split_dir = Path(split_dir)
    sents = _read_lines(split_dir / "sents.txt")
    labels = _read_lines(split_dir / "sentiments.txt")
    if len(sents) != len(labels):
        raise ValueError(
            f"Length mismatch in {split_dir}, {len(sents)} sents vs {len(labels)} labels"
        )
    df = pd.DataFrame({"text": sents, "label": [int(x) for x in labels]})
    bad = df[~df["label"].isin(SENTIMENT_NAMES)]
    if not bad.empty:
        raise ValueError(f"Unexpected label values in {split_dir}, {bad['label'].unique()}")
    return df


def load_corpus(data_root: Path | str) -> Splits:
    """Load all three splits from the corpus root."""
    root = Path(data_root)
    return Splits(
        train=load_split(root / "train"),
        dev=load_split(root / "dev"),
        test=load_split(root / "test"),
    )


def label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return per label count and percentage."""
    counts = df["label"].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame({
        "label_id": counts.index,
        "label_name": [SENTIMENT_NAMES[i] for i in counts.index],
        "count": counts.values,
        "pct": pct.values,
    })
