"""Factorial feature masking within a fixed AttentiveFP architecture."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import scores, fit_graph
from train import prepare_dataset, scaffolds, select_scaffold_split
from graph_models import molecule_graph, ELEMENTS

VARIANTS = ("full", "no_bond_features", "element_only", "element_only_no_bonds")
EPOCHS = 80
MODEL_SEEDS = (42, 43, 44)

def mask_graph(graph, variant):
    """Preserve tensor dimensions, molecular topology and labels."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    out = graph.clone()
    if variant in ("element_only", "element_only_no_bonds"):
        out.x[:, len(ELEMENTS)+1:] = 0
    if variant in ("no_bond_features", "element_only_no_bonds"):
        out.edge_attr.zero_()
    return out

def run(path, split):
    # Single-thread CPU and deterministic ops reduce numerical variability.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cleaned = prepare_dataset(pd.read_csv(path))
    y = cleaned.label.to_numpy(dtype=np.int64)
    groups = np.asarray(scaffolds(cleaned.smiles))
    train, test, actual_seed = select_scaffold_split(y, groups.tolist(), 42+100*split)
    assert set(groups[train]).isdisjoint(groups[test])
    graphs = [molecule_graph(s, int(v)) for s,v in zip(cleaned.smiles,y)]
    results = []
    for seed in MODEL_SEEDS:
        row = {"model_seed": seed, "metrics": {}}
        for variant in VARIANTS:
            a = [mask_graph(graphs[i], variant) for i in train]
            b = [mask_graph(graphs[i], variant) for i in test]
            pred = fit_graph("attentivefp", a, b, seed, EPOCHS)
            row["metrics"][variant] = scores(y[test], pred)
            print(split, seed, variant, row["metrics"][variant], flush=True)
        results.append(row)
    return {"split":split,"split_seed":int(actual_seed),"epochs":EPOCHS,
            "n_train":len(train),"n_test":len(test),"prevalence":float(y[test].mean()),
            "data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "test_smiles_sha256":hashlib.sha256("\n".join(cleaned.iloc[test].smiles).encode()).hexdigest(),
            "runs":results}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/raw/bace.csv"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=run(a.data,a.split)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
    print("ABLATION_RESULT "+json.dumps(r),flush=True)
