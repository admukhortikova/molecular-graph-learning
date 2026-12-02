"""Select a training budget on inner scaffold validation, then refit on outer train."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import scores, fit_graph
from train import prepare_dataset, scaffolds, select_scaffold_split
from graph_models import GraphClassifier, molecule_graph, MODELS

BUDGETS = (20, 40, 80)

def select_epoch(history):
    """Highest validation AP at prespecified budgets; ties favor fewer epochs."""
    return max(BUDGETS, key=lambda e: (history[e-1]["validation_ap"], -e))

def inner_split(y, groups, outer_train, seed):
    a, b, chosen = select_scaffold_split(y[outer_train],
        np.asarray(groups)[outer_train].tolist(), seed)
    return outer_train[a], outer_train[b], chosen

def history_for(kind, fit, validation, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(fit, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(validation, batch_size=64, shuffle=False)
    model = GraphClassifier(kind, fit[0].x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = torch.nn.BCEWithLogitsLoss()
    val_y = np.array([g.y.item() for g in validation])
    history = []
    for epoch in range(1, max(BUDGETS)+1):
        model.train()
        total, count = 0., 0
        for batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y.view(-1))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.num_graphs
            count += batch.num_graphs
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(batch).sigmoid().numpy() for batch in val_loader])
        m = scores(val_y, pred)
        history.append({"epoch": epoch, "train_loss": total/count,
                        "validation_ap": m["average_precision"], "validation_auc": m["roc_auc"]})
    return history

def run(path, split, seed=42):
    torch.set_num_threads(2)
    cleaned = prepare_dataset(pd.read_csv(path))
    y = cleaned.label.to_numpy(dtype=np.int64)
    groups = np.asarray(scaffolds(cleaned.smiles))
    outer, test, outer_seed = select_scaffold_split(y, groups.tolist(), seed+100*split)
    fit, val, inner_seed = inner_split(y, groups, outer, 10042+100*split)
    for a,b in ((fit,val),(fit,test),(val,test)):
        assert set(groups[a]).isdisjoint(groups[b])
    assert set(fit)|set(val) == set(outer)
    graphs = [molecule_graph(s,int(v)) for s,v in zip(cleaned.smiles,y)]
    take = lambda ix: [graphs[i] for i in ix]
    result = {}
    # Select every model's budget using only the inner validation set.
    for kind in MODELS:
        history = history_for(kind, take(fit), take(val), seed)
        chosen = select_epoch(history)
        result[kind] = {"selected_epoch": chosen, "history": history,
            "validation_at_budgets": {str(e):history[e-1] for e in BUDGETS}}
    # Refit from scratch on all outer training data, then evaluate outer test once.
    for kind in MODELS:
        pred = fit_graph(kind, take(outer), take(test), seed, result[kind]["selected_epoch"])
        result[kind]["test"] = scores(y[test], pred)
    return {"split": split, "outer_seed": int(outer_seed), "inner_seed": int(inner_seed),
        "n_fit":len(fit),"n_validation":len(val),"n_test":len(test),
        "validation_prevalence":float(y[val].mean()),"test_prevalence":float(y[test].mean()),
        "data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "test_smiles_sha256":hashlib.sha256("\n".join(cleaned.iloc[test].smiles).encode()).hexdigest(),
        "models": result}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/raw/bace.csv"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=run(a.data,a.split)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
    print("CURVE_RESULT "+json.dumps(r),flush=True)
