"""Reproducible first-pass molecular classification benchmark for MoleculeNet BACE.

No reported results are embedded; run against the original public dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def prepare_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate molecules and labels, canonicalize SMILES, remove label conflicts."""
    if not {"mol", "Class"}.issubset(frame.columns):
        raise ValueError("Expected columns 'mol' (SMILES) and 'Class' (binary label).")
    rows = []
    for smiles, label in zip(frame["mol"], frame["Class"]):
        if pd.isna(smiles) or pd.isna(label):
            continue
        try:
            label = int(label)
        except (TypeError, ValueError):
            continue
        if label not in (0, 1):
            continue
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            continue
        rows.append((Chem.MolToSmiles(mol, canonical=True), label))
    if not rows:
        raise ValueError("No valid molecules with binary labels found.")
    cleaned = pd.DataFrame(rows, columns=["smiles", "label"])
    contradictory = cleaned.groupby("smiles")["label"].nunique()
    conflict_smiles = set(contradictory[contradictory > 1].index)
    cleaned = cleaned[~cleaned["smiles"].isin(conflict_smiles)]
    cleaned = cleaned.drop_duplicates(subset="smiles").reset_index(drop=True)
    if cleaned["label"].nunique() < 2:
        raise ValueError("Need positive and negative examples after cleaning.")
    return cleaned


def to_fingerprints(smiles: pd.Series | list[str]) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    array = np.zeros((len(smiles), 2048), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        fp = generator.GetFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, array[i])
    return array


def scaffolds(smiles: pd.Series | list[str]) -> list[str]:
    return [MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False) for s in smiles]


def select_scaffold_split(y: np.ndarray, groups: list[str], seed: int = 42):
    """Try predetermined group splits until both classes occur in train and test.

    This enforces class support, not performance selection: no model is trained
    and no score is inspected during split selection.
    """
    for attempt in range(100):
        chosen_seed = seed + attempt
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=chosen_seed)
        train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y, groups))
        if len(set(y[train_idx])) == len(set(y[test_idx])) == 2:
            assert set(np.array(groups)[train_idx]).isdisjoint(set(np.array(groups)[test_idx]))
            return train_idx, test_idx, chosen_seed
    raise ValueError("Could not obtain a group split with both classes in each subset.")


def evaluate(data: pd.DataFrame, seed: int = 42) -> dict:
    cleaned = prepare_dataset(data)
    x = to_fingerprints(cleaned["smiles"])
    y = cleaned["label"].to_numpy(dtype=np.int64)
    groups = scaffolds(cleaned["smiles"])
    train, test, split_seed = select_scaffold_split(y, groups, seed)

    random_forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed
    )
    random_forest.fit(x[train], y[train])
    prob = random_forest.predict_proba(x[test])[:, 1]

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(x[train], y[train])
    dummy_prob = dummy.predict_proba(x[test])[:, 1]

    return {
        "dataset": "MoleculeNet BACE (classification)",
        "note": "Single scaffold-group holdout; no validation tuning",
        "seed": seed,
        "split_seed": split_seed,
        "fingerprint": "Morgan radius=2, nBits=2048",
        "n_unique_molecules": int(len(y)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_scaffolds_train": int(len(set(np.array(groups)[train]))),
        "n_scaffolds_test": int(len(set(np.array(groups)[test]))),
        "test_positive_prevalence": float(y[test].mean()),
        "random_forest": {
            "roc_auc": float(roc_auc_score(y[test], prob)),
            "average_precision": float(average_precision_score(y[test], prob)),
        },
        "dummy_prior": {
            "roc_auc": float(roc_auc_score(y[test], dummy_prob)),
            "average_precision": float(average_precision_score(y[test], dummy_prob)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/bace.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.exists():
        parser.error(f"Missing {args.data}; run `python scripts/download_bace.py` first.")
    result = evaluate(pd.read_csv(args.data), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
