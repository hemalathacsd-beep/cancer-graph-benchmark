"""Fold-wise preprocessing (fitted on the training part of each fold only) and leakage-free k-NN graph construction."""
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    """Median imputation + missing-value indicators (only for columns with missing values in training data),
    then z-scoring of every column. Binary columns are z-scored too, which is harmless and keeps distances comparable."""

    def fit(self, X):
        X = X.values.astype(float)
        self.miss_cols = np.where(np.isnan(X).any(0))[0]
        self.imp = SimpleImputer(strategy='median').fit(X)
        Z = self._raw(X)
        self.sc = StandardScaler().fit(Z)
        return self

    def _raw(self, X):
        Z = self.imp.transform(X)
        if len(self.miss_cols):
            Z = np.hstack([Z, np.isnan(X[:, self.miss_cols]).astype(float)])
        return Z

    def transform(self, X):
        return self.sc.transform(self._raw(X.values.astype(float))).astype(np.float32)


def knn_edges(Z, train_idx, k, mode='knn', seed=0):
    """Directed edges src -> dst over all N nodes, where every source is a TRAINING node.
    - mode 'knn'   : each node receives edges from its k nearest training nodes (Euclidean, standardized space;
                     a training node never selects itself).
    - mode 'random': each node receives edges from k training nodes drawn uniformly at random (control).
    Validation and test nodes only receive messages; they never send any, so no information flows from one
    held-out patient to another or into the training nodes (inductive, leakage-free protocol)."""
    N = Z.shape[0]
    tr = np.asarray(train_idx)
    rng = np.random.default_rng(seed)
    Zt = torch.tensor(Z[tr])
    src, dst = [], []
    if mode == 'knn':
        D = torch.cdist(torch.tensor(Z), Zt)                     # N x Ntr
        is_tr = np.zeros(N, bool); is_tr[tr] = True
        pos = {int(n): i for i, n in enumerate(tr)}
        for n in range(N):
            if is_tr[n]:
                D[n, pos[n]] = float('inf')
        nb = torch.topk(D, k, largest=False).indices.numpy()    # N x k (indices into tr)
        for n in range(N):
            src.extend(tr[nb[n]]); dst.extend([n] * k)
    elif mode == 'random':
        for n in range(N):
            cand = tr[tr != n]
            src.extend(rng.choice(cand, k, replace=False)); dst.extend([n] * k)
    else:
        raise ValueError(mode)
    return torch.tensor(np.array([src, dst]), dtype=torch.long)


def transductive_knn_edges(Z, k):
    """Transductive protocol (sensitivity analysis only): one symmetric k-NN graph over ALL patients,
    including validation and test patients, built before training."""
    D = torch.cdist(torch.tensor(Z), torch.tensor(Z))
    D.fill_diagonal_(float('inf'))
    nb = torch.topk(D, k, largest=False).indices
    N = Z.shape[0]
    dst = torch.arange(N).repeat_interleave(k)
    src = nb.reshape(-1)
    ei = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], 1)
    return torch.unique(ei, dim=1)
