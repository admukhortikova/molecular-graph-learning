import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from ablation import mask_graph, VARIANTS
from graph_models import molecule_graph, ELEMENTS

@pytest.mark.parametrize("variant",VARIANTS)
def test_masks_preserve_graph(variant):
    g=molecule_graph("c1ccccc1O",1)
    x,edge=g.x.clone(),g.edge_attr.clone()
    out=mask_graph(g,variant)
    assert torch.equal(out.edge_index,g.edge_index)
    assert torch.equal(out.y,g.y)
    assert out.x.shape==x.shape and out.edge_attr.shape==edge.shape
    n=len(ELEMENTS)+1
    assert torch.equal(out.x[:,:n],x[:,:n])
    if variant.startswith("element_only"):
        assert torch.count_nonzero(out.x[:,n:])==0
    else:
        assert torch.equal(out.x,x)
    if variant in ("no_bond_features","element_only_no_bonds"):
        assert torch.count_nonzero(out.edge_attr)==0
    else:
        assert torch.equal(out.edge_attr,edge)
    assert torch.equal(g.x,x) and torch.equal(g.edge_attr,edge)

def test_invalid_variant():
    with pytest.raises(ValueError):
        mask_graph(molecule_graph("CC",0),"unknown")
