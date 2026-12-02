import sys
from pathlib import Path
import pytest
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from graph_models import molecule_graph, GraphClassifier, MODELS

def test_graph_edges_and_features():
    g = molecule_graph("CCO", 1)
    assert g.x.shape == (3, 21)
    assert g.edge_index.shape == (2, 4)
    assert g.edge_attr.shape == (4, 7)
    assert g.y.item() == 1
    assert {tuple(x) for x in g.edge_index.t().tolist()} == {(0,1),(1,0),(1,2),(2,1)}

def test_single_atom():
    g = molecule_graph("[Na+]", 0)
    assert g.edge_index.shape == (2, 0)
    assert g.edge_attr.shape == (0, 7)

@pytest.mark.parametrize("kind", MODELS)
def test_forward_and_backward(kind):
    graphs = [molecule_graph("CCO", 1), molecule_graph("c1ccccc1", 0)]
    batch = next(iter(DataLoader(graphs, batch_size=2)))
    model = GraphClassifier(kind, batch.x.shape[1])
    out = model(batch)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()
    torch.nn.BCEWithLogitsLoss()(out, batch.y).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
