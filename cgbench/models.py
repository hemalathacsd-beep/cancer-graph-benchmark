"""Neural models. All graph models do NODE-LEVEL classification: one prediction per patient node; there is no
graph-level readout or pooling anywhere."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, TransformerConv
from torch_geometric.utils import scatter, softmax as pyg_softmax


class MLP(nn.Module):
    """Tabular MLP: Linear(S, h) -> ReLU -> Dropout -> Linear(h, 2)."""
    def __init__(self, s, h, p):
        super().__init__()
        self.f1, self.f2, self.p = nn.Linear(s, h), nn.Linear(h, 2), p

    def forward(self, x, g):
        return self.f2(F.dropout(F.relu(self.f1(x)), self.p, self.training))


class GEMLP(nn.Module):
    """Graph-enhanced MLP: [x_i || mean_{j in N(i)} x_j] -> MLP. Neighbours are training patients only."""
    def __init__(self, s, h, p):
        super().__init__()
        self.mlp = MLP(2 * s, h, p)

    def forward(self, x, g):
        ei = g['edge_index']
        agg = scatter(x[ei[0]], ei[1], dim=0, dim_size=x.size(0), reduce='mean')
        return self.mlp(torch.cat([x, agg], 1), g)


class PyGNet(nn.Module):
    """Two message-passing layers (GCN / GraphSAGE / GAT / TransformerConv)."""
    def __init__(self, kind, s, h, p, heads=4):
        super().__init__()
        self.kind, self.p = kind, p
        if kind == 'gcn':
            self.c1, self.c2 = GCNConv(s, h), GCNConv(h, 2)
        elif kind == 'sage':
            self.c1, self.c2 = SAGEConv(s, h, aggr='mean'), SAGEConv(h, 2, aggr='mean')
        elif kind == 'gat':
            self.c1 = GATConv(s, h // heads, heads=heads, dropout=p)
            self.c2 = GATConv(h, 2, heads=1, concat=False, dropout=p)
        elif kind == 'tconv':
            self.c1 = TransformerConv(s, h // heads, heads=heads, dropout=p, root_weight=True)
            self.c2 = TransformerConv(h, 2, heads=1, concat=False, dropout=p, root_weight=True)
        else:
            raise ValueError(kind)

    def forward(self, x, g):
        ei = g['edge_index']
        h = self.c1(x, ei)
        h = F.elu(h) if self.kind == 'gat' else F.relu(h)
        h = F.dropout(h, self.p, self.training)
        return self.c2(h, ei)


class MaskedMHA(nn.Module):
    """Scaled dot-product multi-head attention in which node i attends only to an allowed set of nodes:
    a sparse edge list (k-NN / random / self) or, for global attention, every training node plus itself."""
    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.dh, self.p = heads, d // heads, p
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, g):
        N = x.size(0)
        q, k, v = (f(x).view(N, self.h, self.dh) for f in (self.q, self.k, self.v))
        if g['att'] == 'full':
            tr = g['train_idx']
            s_tr = torch.einsum('nhd,mhd->nhm', q, k[tr]) / math.sqrt(self.dh)        # N x H x Ntr
            s_tr = s_tr.masked_fill(g['self_in_tr'].unsqueeze(1), float('-inf'))      # own column counted once
            s_self = (q * k).sum(-1, keepdim=True) / math.sqrt(self.dh)               # N x H x 1
            a = torch.softmax(torch.cat([s_tr, s_self], -1), -1)
            a = F.dropout(a, self.p, self.training)
            out = torch.einsum('nhm,mhd->nhd', a[..., :-1], v[tr]) + a[..., -1:] * v
            w = a.mean(1)
        else:
            ei = g['att_edges']                                                         # includes self loops
            src, dst = ei
            sc = (q[dst] * k[src]).sum(-1) / math.sqrt(self.dh)                         # E x H
            a = pyg_softmax(sc, dst, num_nodes=N)
            a = F.dropout(a, self.p, self.training)
            out = scatter(a.unsqueeze(-1) * v[src], dst, dim=0, dim_size=N, reduce='sum')
            w = a.mean(1)
        return self.o(out.reshape(N, -1)), w


class GTLayer(nn.Module):
    """Graph Transformer layer (pre-norm): h = h + MHA(LN(h)) over the allowed nodes; h = h + FFN(LN(h))."""
    def __init__(self, d, heads, p):
        super().__init__()
        self.att = MaskedMHA(d, heads, p)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.p = p

    def forward(self, h, g):
        a, w = self.att(self.n1(h), g)
        h = h + F.dropout(a, self.p, self.training)
        h = h + F.dropout(self.ffn(self.n2(h)), self.p, self.training)
        return h, w


class DenseGT(nn.Module):
    """Graph Transformer for node classification on a patient graph. The attention pattern decides WHERE a patient
    may attend: its k-NN training neighbours ('knn'), k random training patients ('random'), all training patients
    ('full' = global attention) or only itself ('self' = no graph). Everything else is identical, which makes the
    four variants a controlled test of the role of the graph and of global attention."""
    def __init__(self, s, h, p, heads=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(s, h)
        self.layers = nn.ModuleList(GTLayer(h, heads, p) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 2))
        self.last_attention = None

    def forward(self, x, g):
        h = self.inp(x)
        for L in self.layers:
            h, w = L(h, g)
        self.last_attention = w.detach()
        return self.out(h)


class FTTransformer(nn.Module):
    """FT-Transformer (Gorishniy et al., 2021): every feature becomes a token; a CLS token attends over the feature
    tokens of the SAME patient. This is attention over features, with no patient graph."""
    def __init__(self, s, h, p, heads=4, layers=2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(s, h) / math.sqrt(h))
        self.b = nn.Parameter(torch.zeros(s, h))
        self.cls = nn.Parameter(torch.zeros(1, 1, h))
        enc = nn.TransformerEncoderLayer(h, heads, 2 * h, p, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 2))

    def forward(self, x, g):
        tok = x.unsqueeze(-1) * self.w + self.b
        tok = torch.cat([self.cls.expand(x.size(0), -1, -1), tok], 1)
        return self.out(self.enc(tok)[:, 0])


def build(name, s, h, p):
    if name == 'MLP':
        return MLP(s, h, p)
    if name == 'GE-MLP':
        return GEMLP(s, h, p)
    if name in ('GCN', 'GraphSAGE', 'GAT', 'GT-TConv', 'GT-TConv (transductive)'):
        return PyGNet({'GCN': 'gcn', 'GraphSAGE': 'sage', 'GAT': 'gat'}.get(name, 'tconv'), s, h, p)
    if name.startswith('GT-'):
        return DenseGT(s, h, p)
    if name == 'FT-Transformer':
        return FTTransformer(s, h, p)
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
