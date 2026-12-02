"""Summarize complete paired results; never substitute missing runs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("random_forest", "gcn", "gin", "attentivefp", "class_prior")
METRICS = ("roc_auc", "average_precision")

def aggregate(directory, output, expected):
    rows = sorted([json.loads(p.read_text()) for p in directory.rglob("split-*.json")],
                  key=lambda r: r["split"])
    if [r["split"] for r in rows] != list(range(expected)):
        raise ValueError("Missing or duplicate split results")
    for key in ("data_sha256", "epochs", "n_total", "model_seed"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"Inconsistent {key}")
    if len({r["test_smiles_sha256"] for r in rows}) != expected:
        raise ValueError("Duplicate test partitions")
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for metric in METRICS:
            a = np.array([r["metrics"][model][metric] for r in rows])
            if not np.isfinite(a).all():
                raise ValueError("Non-finite metrics")
            summary[model][metric] = {"mean": float(a.mean()),
                "std": float(a.std(ddof=1)) if expected > 1 else None,
                "min": float(a.min()), "max": float(a.max())}
    output.mkdir(parents=True, exist_ok=True)
    report = {"n_splits": expected, "summary": summary, "splits": rows}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "per_split.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "split_seed", "n_test", "test_positive_prevalence"] +
                   [f"{m}_{k}" for m in MODELS for k in METRICS])
        for r in rows:
            w.writerow([r["split"], r["split_seed"], r["n_test"], r["test_positive_prevalence"]] +
                       [r["metrics"][m][k] for m in MODELS for k in METRICS])
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for model in MODELS:
            ax.plot(range(1, expected+1), [r["metrics"][model][metric] for r in rows],
                    marker="o", label=model)
        ax.set(xlabel="Scaffold holdout", ylabel=metric.replace("_", " "),
               xticks=range(1, expected+1), ylim=(0, 1),
               title="BACE: matched model comparison")
        ax.legend(ncol=2)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / f"{metric}.png", dpi=160)
        plt.close(fig)
    print(json.dumps({"n_splits": expected, "summary": summary}, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected", type=int, default=10)
    a = p.parse_args()
    aggregate(a.input, a.output, a.expected)
