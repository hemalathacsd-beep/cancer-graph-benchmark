"""Main experiment. Repeated stratified K-fold cross-validation; inside each outer training part, a stratified 20 %
validation split is used for early stopping and for choosing hyper-parameters from a small fixed grid. The outer test
fold is touched once, by the selected model only.

Usage:  python -m cgbench.run --dataset THOR --repeats 3 --folds 5 --out results
"""
import argparse, json, os, time, itertools, warnings
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from .data import LOADERS
from .preprocess import Preprocessor, knn_edges, transductive_knn_edges
from .models import build, n_params
from .metrics import all_metrics

warnings.filterwarnings('ignore')
torch.set_num_threads(1)

K_NEIGH = 8                       # number of nearest training neighbours
MAX_EPOCHS, PATIENCE, WD = 300, 40, 1e-4

SKLEARN_GRIDS = {
    'Logistic Regression': [dict(C=c) for c in (0.01, 0.1, 1, 10)],
    'SVM (RBF)': [dict(C=c) for c in (0.1, 1, 10, 100)],
    'k-NN classifier': [dict(n_neighbors=k) for k in (5, 11, 21, 31)],
    'Random Forest': [dict(max_depth=d, min_samples_leaf=m) for d in (None, 4, 8) for m in (1, 5)],
    'XGBoost': [dict(max_depth=d, learning_rate=l) for d in (2, 4, 6) for l in (0.05, 0.1)],
    'CatBoost': [dict(depth=d, learning_rate=l) for d in (4, 6) for l in (0.05, 0.1)],
}
NEURAL_GRID = [dict(lr=lr, hidden=h) for lr in (1e-3, 1e-2) for h in (64, 128)]
MLP_GRID = [dict(lr=lr, hidden=h) for lr in (1e-3, 1e-2) for h in (128, 256)]
FTT_GRID = [dict(lr=lr, hidden=h) for lr in (1e-3, 3e-3) for h in (32, 64)]
NO_GRAPH = ('MLP', 'FT-Transformer')
NEURAL = ['MLP', 'FT-Transformer', 'GE-MLP', 'GCN', 'GraphSAGE', 'GAT', 'GT-TConv',
          'GT-kNN', 'GT-random', 'GT-global', 'GT-self', 'GT-TConv (transductive)']
DROPOUT = {'FT-Transformer': 0.2, 'GT-kNN': 0.2, 'GT-random': 0.2, 'GT-global': 0.2, 'GT-self': 0.2}


def sk_model(name, hp, seed, pos_rate):
    if name == 'Logistic Regression':
        return LogisticRegression(max_iter=5000, **hp)
    if name == 'SVM (RBF)':
        return SVC(probability=True, random_state=seed, **hp)
    if name == 'k-NN classifier':
        return KNeighborsClassifier(**hp)
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, **hp)
    if name == 'XGBoost':
        return XGBClassifier(n_estimators=500, early_stopping_rounds=30, eval_metric='logloss', random_state=seed,
                             n_jobs=1, verbosity=0, **hp)
    if name == 'CatBoost':
        return CatBoostClassifier(iterations=500, early_stopping_rounds=30, random_seed=seed, thread_count=1,
                                  verbose=False, allow_writing_files=False, **hp)


def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5


def fit_sklearn(name, Z, y, tr, va, te, seed):
    best = None
    for hp in SKLEARN_GRIDS[name]:
        m = sk_model(name, hp, seed, y[tr].mean())
        if name == 'XGBoost':
            m.fit(Z[tr], y[tr], eval_set=[(Z[va], y[va])], verbose=False)
        elif name == 'CatBoost':
            m.fit(Z[tr], y[tr], eval_set=(Z[va], y[va]))
        else:
            m.fit(Z[tr], y[tr])
        pv = m.predict_proba(Z[va])[:, 1]
        score = (safe_auc(y[va], pv), -log_loss(y[va], np.clip(pv, 1e-7, 1 - 1e-7), labels=[0, 1]))
        if best is None or score > best[0]:
            best = (score, hp, m)
    return best[2].predict_proba(Z[te])[:, 1], best[1], None


def graph_inputs(name, Z, tr, va, te, seed):
    N = Z.shape[0]
    if name == 'GT-TConv (transductive)':
        return {'edge_index': transductive_knn_edges(Z, K_NEIGH)}
    mode = {'GT-random': 'random', 'GT-global': 'full', 'GT-self': 'self'}.get(name, 'knn')
    ei = knn_edges(Z, tr, K_NEIGH, 'random' if mode == 'random' else 'knn', seed)
    g = {'edge_index': ei}
    if name.startswith('GT-') and name != 'GT-TConv':
        loops = torch.arange(N).repeat(2, 1)
        if mode == 'full':
            g['att'] = 'full'
            g['train_idx'] = torch.as_tensor(tr)
            g['self_in_tr'] = torch.as_tensor(tr).unsqueeze(0) == torch.arange(N).unsqueeze(1)   # N x Ntr
        else:
            g['att'] = 'sparse'
            g['att_edges'] = loops if mode == 'self' else torch.cat([ei, loops], 1)
    return g


def fit_neural(name, Z, y, tr, va, te, seed):
    x = torch.tensor(Z)
    yt = torch.tensor(y)
    g = graph_inputs(name, Z, tr, va, te, seed)
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
    best = None
    grid = MLP_GRID if name in ('MLP', 'GE-MLP') else FTT_GRID if name == 'FT-Transformer' else NEURAL_GRID
    for hp in grid:
        torch.manual_seed(seed)
        m = build(name, Z.shape[1], hp['hidden'], DROPOUT.get(name, 0.5))
        opt = torch.optim.Adam(m.parameters(), lr=hp['lr'], weight_decay=WD)
        best_va, best_state, wait, hist = 1e9, None, 0, []
        for ep in range(MAX_EPOCHS):
            m.train(); opt.zero_grad()
            if name in NO_GRAPH:                       # patients are independent: compute only what is needed
                out_tr = m(x[tr_t], g)
            else:
                out_tr = m(x, g)[tr_t]
            loss = F.cross_entropy(out_tr, yt[tr_t])
            loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                if name in NO_GRAPH:
                    o_tr, o_va = m(x[tr_t], g), m(x[va_t], g)
                else:
                    o = m(x, g); o_tr, o_va = o[tr_t], o[va_t]
                vl = F.cross_entropy(o_va, yt[va_t]).item()
                hist.append([loss.item(), vl, (o_tr.argmax(1) == yt[tr_t]).float().mean().item(),
                             (o_va.argmax(1) == yt[va_t]).float().mean().item()])
            if vl < best_va - 1e-4:
                best_va, best_state, wait = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        m.load_state_dict(best_state); m.eval()
        with torch.no_grad():
            prob = F.softmax(m(x, g), 1)[:, 1].numpy()
        score = (safe_auc(y[va], prob[va]), -best_va)
        if best is None or score > best[0]:
            best = (score, dict(hp, epochs=len(hist), params=n_params(m)), prob, hist)
    return best[2][te], best[1], best[3]


def run(dataset, repeats, folds, out, models=None, only_repeats=None):
    X, y, info = LOADERS[dataset]()
    os.makedirs(out, exist_ok=True)
    names = models or (list(SKLEARN_GRIDS) + NEURAL)
    path = f'{out}/{dataset}_folds.jsonl'
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r['model'], r['repeat'], r['fold']))
    fh = open(path, 'a')
    for rep in range(repeats):
        if only_repeats is not None and rep not in only_repeats:
            continue
        skf = StratifiedKFold(folds, shuffle=True, random_state=rep)
        for f, (trv, te) in enumerate(skf.split(X, y)):
            tr, va = train_test_split(trv, test_size=0.2, stratify=y[trv], random_state=100 * rep + f)
            pre = Preprocessor().fit(X.iloc[tr])
            Z = pre.transform(X)
            seed = 1000 * rep + f
            for name in names:
                if (name, rep, f) in done:
                    continue
                t0 = time.time()
                if name in SKLEARN_GRIDS:
                    p, hp, hist = fit_sklearn(name, Z, y, tr, va, te, seed)
                else:
                    p, hp, hist = fit_neural(name, Z, y, tr, va, te, seed)
                rec = dict(dataset=dataset, model=name, repeat=rep, fold=f, seconds=round(time.time() - t0, 2),
                           hp=hp, n_train=len(tr), n_val=len(va), n_test=len(te), **all_metrics(y[te], p),
                           test_idx=te.tolist(), prob=np.round(p, 5).tolist(), history=hist)
                fh.write(json.dumps(rec) + '\n'); fh.flush()
                print(f'{dataset} r{rep} f{f} {name:26s} AUC={rec["auroc"]:.4f} acc={rec["accuracy"]:.4f} '
                      f'{rec["seconds"]:.1f}s', flush=True)
    fh.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(LOADERS))
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--out', default='results')
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--only-repeats', nargs='*', type=int)
    a = ap.parse_args()
    run(a.dataset, a.repeats, a.folds, a.out, a.models, a.only_repeats)
