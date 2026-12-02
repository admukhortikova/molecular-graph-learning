import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from bbbp import prepare_bbbp

def test_bbbp_schema_and_conflicts():
    raw=pd.DataFrame({"smiles":["CCO","OCC","CCN","NCC","C1CC1","c1ccccc1","invalid","CCCl"],
                      "p_np":[1,1,0,1,0,1,1,2]})
    cleaned=prepare_bbbp(raw)
    assert len(cleaned)==3
    assert set(cleaned.label)=={0,1}
    assert "CCN" not in set(cleaned.smiles)
    assert "CCCl" not in set(cleaned.smiles)

def test_schema_required():
    with pytest.raises(ValueError):
        prepare_bbbp(pd.DataFrame({"smiles":["CC"]}))
