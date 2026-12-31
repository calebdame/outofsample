"""Print the tables of docs/suspicious-rows.md from the study results.

Usage::

    python benchmarks/suspicious_rows_summary.py classification.jsonl regression.jsonl
"""

from __future__ import annotations

import sys

import pandas as pd

FLAG = "class_share"


def classification(path: str) -> None:
    d = pd.read_json(path, lines=True)
    d["flags_per_error"] = d[f"n_flagged/{FLAG}"] / d["n_wrong"]
    columns = {
        "p_at_k/self_confidence": "top-k precision",
        f"precision/{FLAG}": "flag precision",
        f"recall/{FLAG}": "flag recall",
        "flags_per_error": "flags per wrong label",
    }
    for split in ("dev", "report"):
        part = d[d["split"] == split]
        print(f"\nClassification, {split} datasets: {sorted(part['dataset'].unique())}")
        print(
            part.groupby(["noise", "rate"])[list(columns)]
            .mean()
            .rename(columns=columns)
            .round(2)
            .to_markdown()
        )
        scores = [c for c in d.columns if c.startswith("ap/")]
        print(part.groupby("noise")[scores].mean().round(3).to_markdown())
    report = d[(d["split"] == "report") & (d["noise"] == "uniform") & (d["rate"] == 0.05)]
    print("\nReport datasets, 5% uniform noise, by dataset")
    print(
        report.groupby("dataset")[list(columns)]
        .mean()
        .rename(columns=columns)
        .round(2)
        .to_markdown()
    )
    print("\nReport datasets, by model")
    print(
        d[d["split"] == "report"]
        .groupby("model")[list(columns)]
        .mean()
        .rename(columns=columns)
        .round(2)
        .to_markdown()
    )
    print("\nShare of rows with p_value <= 0.05 (all datasets)")
    print(
        d.groupby("noise")[["clean_p_below_05", "wrong_p_below_05"]].mean().round(3).to_markdown()
    )
    print("\nSuggested label equals the true label on corrupted rows")
    print(d.groupby("noise")[["fix/argmax", "fix/confident_joint"]].mean().round(3).to_markdown())


def regression(path: str) -> None:
    d = pd.read_json(path, lines=True)
    scores = [c for c in d.columns if c.startswith("p_at_k/")]
    for split in ("dev", "report"):
        part = d[d["split"] == split]
        print(f"\nRegression, {split} datasets, top-k precision")
        print(part.groupby(["noise", "rate"])[scores].mean().round(3).to_markdown())
        print(part.groupby("dataset")[scores].mean().round(3).to_markdown())
        print(part.groupby("model")[scores].mean().round(3).to_markdown())
    valid = [c for c in d.columns if c.startswith("clean_p_below_05/")]
    print("\nShare of clean rows with p_value <= 0.05")
    print(d[valid].mean().round(3).to_markdown())


if __name__ == "__main__":
    classification(sys.argv[1])
    if len(sys.argv) > 2:
        regression(sys.argv[2])
