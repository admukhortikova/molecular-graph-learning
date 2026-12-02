"""Aggregate inner validation trajectories and matched outer test scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS=("gcn","gin","attentivefp")
BUDGETS=(20,40,80)
def stats(a):
    return {"mean":float(np.mean(a)),"std":float(np.std(a,ddof=1))}
def aggregate(source, output, reference):
    rows=sorted([json.loads(p.read_text()) for p in source.rglob("curve-*.json")],key=lambda r:r["split"])
    old=json.loads(reference.read_text())["splits"]
    if [r["split"] for r in rows]!=list(range(10)):
        raise ValueError("Expected ten complete runs")
    for r,o in zip(rows,old):
        assert r["split"]==o["split"] and r["test_smiles_sha256"]==o["test_smiles_sha256"]
        assert r["data_sha256"]==o["data_sha256"]
    summary={}
    for m in MODELS:
        items=[r["models"][m] for r in rows]
        summary[m]={"selected_epochs":{str(e):sum(v["selected_epoch"]==e for v in items) for e in BUDGETS},
          "validation_ap":{str(e):stats([v["validation_at_budgets"][str(e)]["validation_ap"] for v in items]) for e in BUDGETS},
          "test":{k:stats([v["test"][k] for v in items]) for k in ("roc_auc","average_precision")},
          "paired_delta_vs_fixed20":{k:stats([v["test"][k]-o["metrics"][m][k] for v,o in zip(items,old)]) for k in ("roc_auc","average_precision")}}
    output.mkdir(parents=True,exist_ok=True)
    (output/"learning_summary.json").write_text(json.dumps({"summary":summary,"splits":rows},indent=2)+"\n")
    for field in ("train_loss","validation_ap","validation_auc"):
        fig,ax=plt.subplots(figsize=(8,5))
        for m in MODELS:
            a=np.array([[h[field] for h in r["models"][m]["history"]] for r in rows])
            mean=a.mean(axis=0)
            sd=a.std(axis=0,ddof=1)
            x=np.arange(1,81)
            line,=ax.plot(x,mean,label=m)
            ax.fill_between(x,mean-sd,mean+sd,color=line.get_color(),alpha=.12)
        for e in BUDGETS: ax.axvline(e,ls=":",color="gray",alpha=.45)
        ax.set(xlabel="Epoch",ylabel=field.replace("_"," "),title="Inner scaffold validation: mean and split SD")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/f"{field}.svg")
        plt.close(fig)
    print("CURVE_SUMMARY "+json.dumps(summary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=Path("reports/summary.json"))
    a=p.parse_args()
    aggregate(a.input,a.output,a.reference)
