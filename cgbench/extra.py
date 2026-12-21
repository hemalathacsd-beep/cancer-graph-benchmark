"""Supplementary experiment: sensitivity of the graph models to the number of neighbours k
(5-fold CV, repeat 0; data set given with --dataset, default WDBC).
Usage: python -m cgbench.extra ksens --dataset WDBC --out results_extra
"""
import sys, json, os, time
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from . import run as R
from .data import LOADERS
from .preprocess import Preprocessor
from .metrics import all_metrics


def ksens(out, dataset='WDBC'):
    X, y, _ = LOADERS[dataset]()
    fh = open(f'{out}/ksens.jsonl', 'a')
    for k in (4, 16, 32):
        R.K_NEIGH = k
        for f, (trv, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
            tr, va = train_test_split(trv, test_size=0.2, stratify=y[trv], random_state=f)
            Z = Preprocessor().fit(X.iloc[tr]).transform(X)
            for m in ('GE-MLP', 'GCN', 'GraphSAGE', 'GAT', 'GT-kNN'):
                p, hp, _ = R.fit_neural(m, Z, y, tr, va, te, f)
                rec = dict(dataset=dataset, model=m, k=k, fold=f, **all_metrics(y[te], p)); fh.write(json.dumps(rec) + '\n'); fh.flush()
                print('ksens', k, f, m, round(rec['auroc'], 4), flush=True)


if __name__ == '__main__':
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'results_extra'
    os.makedirs(out, exist_ok=True)
    ds = sys.argv[sys.argv.index('--dataset') + 1] if '--dataset' in sys.argv else 'WDBC'
    {'ksens': ksens}[sys.argv[1]](out, ds)
