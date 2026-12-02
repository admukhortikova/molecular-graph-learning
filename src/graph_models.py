"""Molecular graph featurization and graph-level binary classifiers."""
import torch
from torch import nn
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GINConv, AttentiveFP, global_mean_pool

ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53)
BONDS = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
         Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
MODELS = ("gcn", "gin", "attentivefp")

def one_hot(value, choices):
    return [float(value == v) for v in choices] + [float(value not in choices)]

def molecule_graph(smiles, label):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid molecule")
    nodes = []
    for atom in mol.GetAtoms():
        nodes.append(one_hot(atom.GetAtomicNum(), ELEMENTS)
                     + one_hot(atom.GetDegree(), (0, 1, 2, 3, 4, 5))
                     + [float(atom.GetFormalCharge()), float(atom.GetIsAromatic()),
                        float(atom.IsInRing()), float(atom.GetTotalNumHs())])
    edges, features = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        attr = one_hot(bond.GetBondType(), BONDS) + [
            float(bond.GetIsConjugated()), float(bond.IsInRing())]
        edges.extend([(i, j), (j, i)])
        features.extend([attr, attr])
    return Data(x=torch.tensor(nodes, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
                edge_attr=torch.tensor(features, dtype=torch.float32).reshape(-1, 7),
                y=torch.tensor([label], dtype=torch.float32))

class GraphClassifier(nn.Module):
    def __init__(self, kind, in_dim, hidden=48):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unknown graph model: {kind}")
        self.kind = kind
        if kind == "attentivefp":
            self.net = AttentiveFP(in_dim, hidden, 1, 7, num_layers=2,
                                   num_timesteps=2, dropout=0.2)
        else:
            self.layers = nn.ModuleList()
            for d in (in_dim, hidden, hidden):
                if kind == "gcn":
                    self.layers.append(GCNConv(d, hidden))
                else:
                    self.layers.append(GINConv(nn.Sequential(
                        nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden))))
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                      nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, batch):
        if self.kind == "attentivefp":
            return self.net(batch.x, batch.edge_index, batch.edge_attr, batch.batch).view(-1)
        x = batch.x
        for layer in self.layers:
            x = layer(x, batch.edge_index).relu()
        return self.head(global_mean_pool(x, batch.batch)).view(-1)
