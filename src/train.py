"""Training entry point for one experiment."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
import inspect

from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# transformers 4.46 renamed the ``tokenizer`` keyword to ``processing_class``.
# Detect which one the installed version accepts so the code works on both.
_TRAINER_TOKENIZER_KW = (
    "processing_class"
    if "processing_class" in inspect.signature(Trainer.__init__).parameters
    else "tokenizer"
)

from .data import NUM_LABELS, Splits
from .losses import FocalLoss, compute_class_weights
from .metrics import compute_metrics
from .model import WeightedTrainer, build_model
from .preprocess import preprocess_texts


@dataclass
class ExperimentConfig:
    name: str
    use_class_weights: bool = False
    focal_gamma: float = 0.0  # zero disables focal loss
    model_name: str = "vinai/phobert-base-v2"
    max_length: int = 128
    train_batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    epochs: int = 5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    output_root: str = "outputs"
    fp16: bool = True
    train_subset: int | None = None
    eval_subset: int | None = None
    metric_for_best_model: str = "macro_f1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_hf(df: pd.DataFrame, tokenizer, max_length: int, segment: bool = True) -> Dataset:
    texts = preprocess_texts(df["text"].tolist()) if segment else df["text"].tolist()
    ds = Dataset.from_dict({"text": texts, "label": df["label"].tolist()})

    def _tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    ds = ds.map(_tok, batched=True, remove_columns=["text"])
    return ds


def train_one(cfg: ExperimentConfig, splits: Splits) -> dict:
    """Run one experiment end to end. Returns the eval on test metrics dict."""
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_root) / "models" / cfg.name
    metrics_dir = Path(cfg.output_root) / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = build_model(cfg.model_name)
    train_df, dev_df, test_df = splits.train, splits.dev, splits.test
    if cfg.train_subset:
        train_df = train_df.head(cfg.train_subset)
    if cfg.eval_subset:
        dev_df = dev_df.head(cfg.eval_subset)
        test_df = test_df.head(cfg.eval_subset)

    train_ds = _to_hf(train_df, tokenizer, cfg.max_length)
    dev_ds = _to_hf(dev_df, tokenizer, cfg.max_length)
    test_ds = _to_hf(test_df, tokenizer, cfg.max_length)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    class_weights = None
    focal_loss = None
    if cfg.focal_gamma > 0:
        alpha = compute_class_weights(train_df["label"]) if cfg.use_class_weights else None
        focal_loss = FocalLoss(gamma=cfg.focal_gamma, alpha=alpha)
    elif cfg.use_class_weights:
        class_weights = compute_class_weights(train_df["label"])

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=True,
        logging_steps=50,
        report_to=[],
        fp16=cfg.fp16 and torch.cuda.is_available(),
        seed=cfg.seed,
        dataloader_num_workers=2,
    )

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": dev_ds,
        "data_collator": collator,
        _TRAINER_TOKENIZER_KW: tokenizer,
        "compute_metrics": compute_metrics,
        "class_weights": class_weights,
        "focal_loss": focal_loss,
    }
    trainer = WeightedTrainer(**trainer_kwargs)

    trainer.train()

    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    dev_metrics = trainer.evaluate(dev_ds, metric_key_prefix="dev")

    pred = trainer.predict(test_ds)
    logits = pred.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    test_preds = np.argmax(logits, axis=-1).tolist()
    test_labels = pred.label_ids.tolist()

    summary = {
        "config": asdict(cfg),
        "dev": dev_metrics,
        "test": test_metrics,
        "predictions": {
            "y_pred": test_preds,
            "y_true": test_labels,
        },
    }
    out_json = metrics_dir / f"{cfg.name}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[{cfg.name}] saved metrics to {out_json}")

    return summary


def all_experiments() -> list[ExperimentConfig]:
    """The four ablation experiments documented in the spec."""
    return [
        ExperimentConfig(name="vanilla"),
        ExperimentConfig(name="weighted_ce", use_class_weights=True),
        ExperimentConfig(name="focal_g2", focal_gamma=2.0),
        ExperimentConfig(name="focal_weighted", focal_gamma=2.0, use_class_weights=True),
    ]
