"""Run all four ablation experiments end to end.

Usage.
    python -m scripts.run_all --data-root data/vsfc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis import (
    plot_confusion_matrix,
    plot_f1_by_length,
    summary_table_markdown,
)
from src.data import load_corpus
from src.train import all_experiments, train_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/vsfc")
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--only", nargs="*", default=None, help="Subset of experiment names")
    p.add_argument("--smoke", action="store_true", help="Tiny one epoch CPU smoke run")
    args = p.parse_args()

    splits = load_corpus(args.data_root)
    print(f"Loaded {len(splits.train)} train, {len(splits.dev)} dev, {len(splits.test)} test")

    configs = all_experiments()
    if args.only:
        configs = [c for c in configs if c.name in set(args.only)]
    if args.smoke:
        for c in configs:
            c.epochs = 1
            c.train_subset = 200
            c.eval_subset = 100
            c.train_batch_size = 8
            c.eval_batch_size = 16
            c.fp16 = False
            c.output_root = args.output_root + "_smoke"

    summaries: dict[str, dict] = {}
    for cfg in configs:
        cfg.output_root = args.output_root if not args.smoke else cfg.output_root
        summary = train_one(cfg, splits)
        summaries[cfg.name] = summary
        y_pred = summary["predictions"]["y_pred"]
        y_true = summary["predictions"]["y_true"]
        plot_confusion_matrix(
            y_true,
            y_pred,
            Path(cfg.output_root) / "figures" / f"cm_{cfg.name}.png",
            title=cfg.name,
        )

    md = summary_table_markdown(summaries)
    print("\n=== Test set summary ===\n" + md)
    Path(args.output_root + "/metrics").mkdir(parents=True, exist_ok=True)
    (Path(args.output_root) / "metrics" / "summary.md").write_text(md, encoding="utf-8")
    (Path(args.output_root) / "metrics" / "all_summaries.json").write_text(
        json.dumps(
            {k: {"config": v["config"], "test": v["test"], "dev": v["dev"]}
             for k, v in summaries.items()},
            indent=2, default=float,
        ),
        encoding="utf-8",
    )

    best_name = max(summaries, key=lambda k: summaries[k]["test"]["test_macro_f1"])
    print(f"\nBest model, {best_name}")
    best = summaries[best_name]
    texts = splits.test["text"].tolist()
    from src.analysis import f1_by_length
    length_df = f1_by_length(texts, best["predictions"]["y_true"], best["predictions"]["y_pred"])
    plot_f1_by_length(
        length_df,
        Path(args.output_root) / "figures" / f"length_{best_name}.png",
        title=f"F1 by length, {best_name}",
    )
    print(length_df.to_string(index=False))


if __name__ == "__main__":
    main()
