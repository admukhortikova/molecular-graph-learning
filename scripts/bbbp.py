"""Evaluate fixed BACE-informed protocols on the distinct BBBP endpoint."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import fit_graph, scores
from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints
from graph_models import molecule_graph
from ablation import mask_graph, VARIANTS, MODEL_SEEDS, EPOCHS

URL="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv"
GNNS=("gcn","gin","attentivefp")
NAMES=("gcn","gin","attentivefp","no_bond_features","element_only","element_only_no_bonds")
def download(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        try:
            urlretrieve(URL,path)
        except Exception:
            path.unlink(missing_ok=True)
            raise

def prepare_bbbp(raw):
    if not {"smiles","p_np"}.issubset(raw.columns):
        raise ValueError("BBBP requires smiles and p_np")
    labels=pd.to_numeric(raw.p_np,errors="coerce")
    valid=raw.loc[labels.isin([0,1])].copy()
    valid=valid.rename(columns={"smiles":"mol","p_np":"Class"})
    # Reject zero-atom molecules as graph construction requires at least one node.
    cleaned=prepare_dataset(valid[["mol","Class"]])
    return cleaned.loc[cleaned.smiles.map(lambda s: Chem.MolFromSmiles(s).GetNumAtoms()>0)].reset_index(drop=True)

def run(path,split):
    if not 0<=split<10:
        raise ValueError("Split must be 0..9")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw=pd.read_csv(path)
    cleaned=prepare_bbbp(raw)
    y=cleaned.label.to_numpy(dtype=np.int64)
    groups=np.asarray(scaffolds(cleaned.smiles))
    train,test,chosen=select_scaffold_split(y,groups.tolist(),42+100*split)
    assert set(groups[train]).isdisjoint(groups[test])
    graphs=[molecule_graph(s,int(v)) for s,v in zip(cleaned.smiles,y)]
    fp=to_fingerprints(cleaned.smiles)
    runs=[]
    for seed in MODEL_SEEDS:
        rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=1,random_state=seed)
        rf.fit(fp[train],y[train])
        m={"random_forest":scores(y[test],rf.predict_proba(fp[test])[:,1]),
           "class_prior":scores(y[test],np.full(len(test),y[train].mean()))}
        for kind in GNNS:
            m[kind]=scores(y[test],fit_graph(kind,[graphs[i] for i in train],[graphs[i] for i in test],seed,EPOCHS))
            print(split,seed,kind,m[kind],flush=True)
        for variant in VARIANTS[1:]:
            a=[mask_graph(graphs[i],variant) for i in train]
            b=[mask_graph(graphs[i],variant) for i in test]
            m[variant]=scores(y[test],fit_graph("attentivefp",a,b,seed,EPOCHS))
            print(split,seed,variant,m[variant],flush=True)
        runs.append({"model_seed":seed,"metrics":m})
    return {"dataset":"MoleculeNet BBBP","split":split,"split_seed":int(chosen),
            "epochs":EPOCHS,"raw_rows":len(raw),"n_total":len(y),"n_positive":int(y.sum()),
            "n_train":len(train),"n_test":len(test),"test_prevalence":float(y[test].mean()),
            "n_train_scaffolds":len(set(groups[train])),"n_test_scaffolds":len(set(groups[test])),
            "data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "test_smiles_sha256":hashlib.sha256("\n".join(cleaned.iloc[test].smiles).encode()).hexdigest(),
            "runs":runs}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/raw/BBBP.csv"))
    p.add_argument("--split",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    download(a.data)
    r=run(a.data,a.split)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
    print("BBBP_RESULT "+json.dumps(r),flush=True)
