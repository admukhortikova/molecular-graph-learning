"""Aggregate BBBP model and ablation scores over matched scaffold holdouts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS=("random_forest","gcn","gin","attentivefp","class_prior","no_bond_features","element_only","element_only_no_bonds")
METRICS=("roc_auc","average_precision")
def stats(a):
    a=np.asarray(a,dtype=float)
    if not np.isfinite(a).all(): raise ValueError("Nonfinite result")
    return {"mean":float(a.mean()),"std":float(a.std(ddof=1)),
            "min":float(a.min()),"max":float(a.max())}
def aggregate(source,output):
    rows=sorted([json.loads(p.read_text()) for p in source.rglob("bbbp-*.json")],key=lambda r:r["split"])
    if [r["split"] for r in rows]!=list(range(10)): raise ValueError("Missing splits")
    for k in ("dataset","data_sha256","n_total","n_positive","raw_rows"):
        if len({r[k] for r in rows})!=1: raise ValueError(f"Inconsistent {k}")
    if len({r["test_smiles_sha256"] for r in rows})!=10: raise ValueError("Duplicate partitions")
    for r in rows:
        assert r["epochs"]==80 and tuple(s["model_seed"] for s in r["runs"])==(42,43,44)
    a={m:{k:np.array([[s["metrics"][m][k] for s in r["runs"]] for r in rows]).mean(axis=1)
          for k in METRICS} for m in MODELS}
    summary={m:{k:stats(a[m][k]) for k in METRICS} for m in MODELS}
    effects={k:{m:stats(a[m][k]-a["attentivefp"][k]) for m in MODELS[5:]} for k in METRICS}
    report={"summary":summary,"paired_ablation":effects,"splits":rows}
    output.mkdir(parents=True,exist_ok=True)
    (output/"bbbp_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    with (output/"bbbp_per_seed.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","seed","model",*METRICS])
        for r in rows:
            for s in r["runs"]:
                for m in MODELS:
                    w.writerow([r["split"],s["model_seed"],m,*[s["metrics"][m][k] for k in METRICS]])
    for k in METRICS:
        for name,models,labels in [
            ("models",MODELS[:5],("RF","GCN","GIN","AttentiveFP","Prior")),
            ("ablation",("attentivefp",)+MODELS[5:],("Full","No bond features","Element only","Both masked"))]:
            fig,ax=plt.subplots(figsize=(8,5))
            for i in range(10):
                ax.plot(range(len(models)),[a[m][k][i] for m in models],color="gray",alpha=.25,marker="o",ms=3)
            ax.errorbar(range(len(models)),[summary[m][k]["mean"] for m in models],
                        yerr=[summary[m][k]["std"] for m in models],color="black",marker="o",capsize=4)
            ax.set(xticks=range(len(models)),xticklabels=labels,ylabel=k.replace("_"," "),ylim=(0,1),
                   title="BBBP "+name+" (mean ± split SD; 3 seeds per split)")
            fig.tight_layout();fig.savefig(output/f"bbbp_{name}_{k}.svg");plt.close(fig)
    print("BBBP_SUMMARY "+json.dumps({"summary":summary,"paired_ablation":effects,
          "raw_rows":rows[0]["raw_rows"],"n_total":rows[0]["n_total"],"n_positive":rows[0]["n_positive"]}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();aggregate(a.input,a.output)
