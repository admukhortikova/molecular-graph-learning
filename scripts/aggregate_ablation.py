"""Summarize seed-averaged paired feature ablations on ten holdouts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS=("full","no_bond_features","element_only","element_only_no_bonds")
METRICS=("roc_auc","average_precision")
SEEDS=(42,43,44)

def stats(a):
    a=np.asarray(a,dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite metric")
    return {"mean":float(a.mean()),"std":float(a.std(ddof=1)),"min":float(a.min()),"max":float(a.max())}

def aggregate(source,output,reference):
    rows=sorted([json.loads(p.read_text()) for p in source.rglob("ablation-*.json")],key=lambda r:r["split"])
    old=json.loads(reference.read_text())["splits"]
    if [r["split"] for r in rows]!=list(range(10)):
        raise ValueError("Expected ten distinct holdouts")
    for r,o in zip(rows,old):
        assert r["test_smiles_sha256"]==o["test_smiles_sha256"] and r["data_sha256"]==o["data_sha256"]
        assert r["epochs"]==80 and tuple(v["model_seed"] for v in r["runs"])==SEEDS
    # Average over training seeds WITHIN a split before summarizing across splits.
    arrays={v:{k:np.array([[s["metrics"][v][k] for s in r["runs"]] for r in rows])
              for k in METRICS} for v in VARIANTS}
    summary={v:{k:stats(arrays[v][k].mean(axis=1)) for k in METRICS} for v in VARIANTS}
    effects={}
    for k in METRICS:
        f,b,a,ab=[arrays[v][k].mean(axis=1) for v in VARIANTS]
        effects[k]={"bond_removal_full_atoms":stats(b-f),"atom_removal_full_bonds":stats(a-f),
                    "both_removed":stats(ab-f),"interaction":stats(ab-a-b+f)}
    output.mkdir(parents=True,exist_ok=True)
    (output/"ablation_summary.json").write_text(json.dumps({"summary":summary,"paired_effects":effects,"splits":rows},indent=2)+"\n")
    with (output/"ablation_per_seed.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","model_seed","variant",*METRICS])
        for r in rows:
            for s in r["runs"]:
                for v in VARIANTS:
                    w.writerow([r["split"],s["model_seed"],v,*[s["metrics"][v][k] for k in METRICS]])
    labels=("Full","No bond features","Element only","Both masked")
    for k in METRICS:
        fig,ax=plt.subplots(figsize=(8,5))
        vals=[arrays[v][k].mean(axis=1) for v in VARIANTS]
        for i in range(10):
            ax.plot(range(4),[v[i] for v in vals],color="gray",alpha=.25,marker="o",ms=3)
        ax.errorbar(range(4),[v.mean() for v in vals],yerr=[v.std(ddof=1) for v in vals],
                    color="black",marker="o",capsize=4,label="Mean ± split SD")
        ax.set(xticks=range(4),xticklabels=labels,ylabel=k.replace("_"," "),ylim=(0,1),
               title="AttentiveFP feature ablation (3 seeds per split)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/f"ablation_{k}.svg")
        plt.close(fig)
    print("ABLATION_SUMMARY "+json.dumps({"summary":summary,"paired_effects":effects}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=Path("reports/summary.json"))
    a=p.parse_args()
    aggregate(a.input,a.output,a.reference)
