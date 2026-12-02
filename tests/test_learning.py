import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from learning_curves import select_epoch, inner_split

def test_budget_selection():
    history=[{"validation_ap":0.1} for _ in range(80)]
    history[19]["validation_ap"]=0.7
    history[39]["validation_ap"]=0.7
    history[79]["validation_ap"]=0.6
    history[4]["validation_ap"]=0.99
    assert select_epoch(history)==20

def test_inner_groups():
    groups=np.repeat(np.arange(12),2)
    y=np.tile([0,1],12)
    outer=np.arange(20)
    a,b,_=inner_split(y,groups,outer,42)
    assert set(a)|set(b)==set(outer)
    assert set(groups[a]).isdisjoint(groups[b])
    assert set(a).isdisjoint(range(20,24))
    assert set(b).isdisjoint(range(20,24))
