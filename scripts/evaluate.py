"""Fit each model on one prespecified scaffold holdout."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import rdkit
import sklearn
import torch_geometric
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints
from graph_models import GraphClassifier, molecule_graph, MODELS

def scores(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p))}

def fit_graph(kind, train_graphs, test_graphs, seed, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_graphs, batch_size=64, shuffle=True, generator=generator)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)
    model = GraphClassifier(kind, train_graphs[0].x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = torch.nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y.view(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss: {kind}, epoch {epoch}")
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(batch).sigmoid().cpu().numpy() for batch in test_loader])

def run(path, split, epochs=20, seed=42):
    if split < 0 or epochs < 1:
        raise ValueError("Invalid split or epoch count")
    torch.set_num_threads(2)
    cleaned = prepare_dataset(pd.read_csv(path))
    y = cleaned["label"].to_numpy(dtype=np.int64)
    groups = scaffolds(cleaned["smiles"])
    train, test, split_seed = select_scaffold_split(y, groups, seed + 100 * split)
    assert set(np.array(groups)[train]).isdisjoint(set(np.array(groups)[test]))
    fp = to_fingerprints(cleaned["smiles"])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=2)
    rf.fit(fp[train], y[train])
    results = {"random_forest": scores(y[test], rf.predict_proba(fp[test])[:, 1]),
               "class_prior": scores(y[test], np.full(len(test), y[train].mean()))}
    graphs = [molecule_graph(s, int(v)) for s, v in zip(cleaned["smiles"], y)]
    train_graphs, test_graphs = [graphs[i] for i in train], [graphs[i] for i in test]
    for kind in MODELS:
        p = fit_graph(kind, train_graphs, test_graphs, seed, epochs)
        results[kind] = scores(y[test], p)
        print(kind, results[kind], flush=True)
    return {"split": split, "split_seed": int(split_seed), "model_seed": seed,
            "epochs": epochs, "n_total": len(y), "n_train": len(train), "n_test": len(test),
            "test_positive_prevalence": float(y[test].mean()),
            "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "test_smiles_sha256": hashlib.sha256("\n".join(cleaned.iloc[test]["smiles"]).encode()).hexdigest(),
            "versions": {"torch": torch.__version__, "pyg": torch_geometric.__version__,
                         "rdkit": rdkit.__version__, "sklearn": sklearn.__version__},
            "metrics": results}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/bace.csv"))
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = run(args.data, args.split, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
