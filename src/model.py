"""Model construction and a Trainer subclass that swaps in custom losses."""

from __future__ import annotations

import inspect

import torch
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
)

from .data import NUM_LABELS, SENTIMENT_NAMES
from .losses import FocalLoss

# transformers 4.46 renamed the Trainer ``tokenizer`` keyword to ``processing_class``.
_TRAINER_INIT_PARAMS = set(inspect.signature(Trainer.__init__).parameters)
_USE_PROCESSING_CLASS = "processing_class" in _TRAINER_INIT_PARAMS and "tokenizer" not in _TRAINER_INIT_PARAMS


def build_model(model_name: str = "vinai/phobert-base-v2"):
    """Load tokenizer and classification head."""
    id2label = SENTIMENT_NAMES
    label2id = {v: k for k, v in id2label.items()}
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
    )
    return tokenizer, model


class WeightedTrainer(Trainer):
    """Trainer that uses a configurable loss function.

    Pass either ``class_weights``, a one dimensional tensor, for weighted cross entropy,
    or ``focal_loss``, a ``FocalLoss`` instance that may itself carry alpha,
    or neither for standard cross entropy.
    """

    def __init__(
        self,
        *args,
        class_weights: torch.Tensor | None = None,
        focal_loss: FocalLoss | None = None,
        **kwargs,
    ):
        # Bridge the transformers 4.46 rename. If the caller passed ``tokenizer``
        # but the installed Trainer wants ``processing_class``, translate it.
        if _USE_PROCESSING_CLASS and "tokenizer" in kwargs:
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        elif not _USE_PROCESSING_CLASS and "processing_class" in kwargs:
            kwargs["tokenizer"] = kwargs.pop("processing_class")
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights
        self._focal_loss = focal_loss
        if class_weights is not None and focal_loss is not None and focal_loss.alpha is not None:
            raise ValueError(
                "Provide class_weights via FocalLoss(alpha=...) or class_weights, not both."
            )

    def compute_loss(self, model, inputs, return_outputs=False, **_):  # type: ignore[override]
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self._focal_loss is not None:
            self._focal_loss.to(logits.device)
            loss = self._focal_loss(logits, labels)
        elif self._class_weights is not None:
            weight = self._class_weights.to(logits.device)
            loss = nn.functional.cross_entropy(logits, labels, weight=weight)
        else:
            loss = nn.functional.cross_entropy(logits, labels)

        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss
