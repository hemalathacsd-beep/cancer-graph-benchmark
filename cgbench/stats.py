"""Summary tables and significance tests from results/<DATASET>_folds.jsonl.

- mean, SD and 95 % CI over the R x K outer test folds
- Friedman test over models (blocks = folds) and the Nemenyi critical difference
- pairwise comparisons with the corrected resampled t-test (Nadeau & Bengio, 2003), which accounts for the overlap
  of training sets in repeated cross-validation, plus the Wilcoxon signed-rank test; Holm correction across pairs
Usage: python -m cgbench.stats --res results --out tables
"""
import argparse, json, glob, os
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ['auroc', 'auprc', 'accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc',
           'brier']
ORDER = ['Logistic Regression', 'SVM (RBF)', 'k-NN classifier', 'Random Forest', 'XGBoost', 'CatBoost', 'MLP',
         'FT-Transformer', 'GE-MLP', 'GCN', 'GraphSAGE', 'GAT', 'GT-TConv', 'GT-kNN', 'GT-random', 'GT-global',
         'GT-self', 'GT-TConv (transductive)']
MAIN = [m for m in ORDER if m != 'GT-TConv (transductive)']       # the transductive run is a sensitivity analysis


def load(res):
    rows = []
    for p in glob.glob(f'{res}/*_folds.jsonl'):
        for l in open(p):
            r = json.loads(l)
            r.pop('prob', None); r.pop('history', None); r.pop('test_idx', None)
            rows.append(r)
    return pd.DataFrame(rows)


def ci95(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def summary(df):
    out = []
    for (d, m), g in df.groupby(['dataset', 'model']):
        row = dict(dataset=d, model=m, folds=len(g))
        for k in METRICS:
            lo, hi = ci95(g[k])
            row[k] = g[k].mean(); row[k + '_sd'] = g[k].std(ddof=1); row[k + '_lo'] = lo; row[k + '_hi'] = hi
        row['seconds'] = g['seconds'].mean()
        out.append(row)
    s = pd.DataFrame(out)
    s['order'] = s['model'].map({m: i for i, m in enumerate(ORDER)})
    return s.sort_values(['dataset', 'order']).drop(columns='order')


def corrected_t(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for paired fold scores a, b (two-sided)."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n)
    run = 0
    for i, j in enumerate(o):
        run = max(run, (n - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def nemenyi_cd(k, n, alpha=0.05):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6 * n))


def pivot(df, dataset, metric, models):
    g = df[(df.dataset == dataset) & df.model.isin(models)]
    return g.pivot_table(index=['repeat', 'fold'], columns='model', values=metric)[models]


def friedman(df, dataset, metric='auroc', models=MAIN):
    P = pivot(df, dataset, metric, models).dropna()
    chi, p = stats.friedmanchisquare(*[P[m] for m in models])
    ranks = P.rank(axis=1, ascending=False).mean()            # rank 1 = best
    return dict(dataset=dataset, metric=metric, n_blocks=len(P), k=len(models), chi2=chi, p=p,
                cd=nemenyi_cd(len(models), len(P))), ranks.sort_values()


def pairwise(df, dataset, ref, others, metric='auroc'):
    g = df[df.dataset == dataset]
    n_train = g.n_train.mean() + g.n_val.mean(); n_test = g.n_test.mean()
    P = pivot(df, dataset, metric, [ref] + others).dropna()
    rows = []
    for m in others:
        t, p_t = corrected_t(P[ref], P[m], n_train, n_test)
        try:
            p_w = stats.wilcoxon(P[ref], P[m]).pvalue
        except ValueError:
            p_w = 1.0
        rows.append(dict(dataset=dataset, reference=ref, model=m, metric=metric, diff=(P[ref] - P[m]).mean(),
                         t=t, p_corrected_t=p_t, p_wilcoxon=p_w))
    r = pd.DataFrame(rows)
    r['p_holm_t'] = holm(r.p_corrected_t); r['p_holm_wilcoxon'] = holm(r.p_wilcoxon)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--res', default='results'); ap.add_argument('--out', default='tables')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load(a.res)
    s = summary(df); s.to_csv(f'{a.out}/summary.csv', index=False)
    fr, rk, pw = [], [], []
    for d in sorted(df.dataset.unique()):
        models = [m for m in MAIN if m in set(df[df.dataset == d].model)]
        for metric in ('auroc', 'f1', 'mcc'):
            f, ranks = friedman(df, d, metric, models); fr.append(f)
            if metric == 'auroc':
                rk.append(ranks.rename(d))
        best = s[(s.dataset == d) & s.model.isin(models)].sort_values('auroc', ascending=False).model.iloc[0]
        pw.append(pairwise(df, d, 'GT-kNN', [m for m in models if m != 'GT-kNN']))
        pw.append(pairwise(df, d, best, [m for m in models if m != best]))
        if 'GT-TConv (transductive)' in set(df[df.dataset == d].model):
            pw.append(pairwise(df, d, 'GT-TConv (transductive)', ['GT-TConv']))
    pd.DataFrame(fr).to_csv(f'{a.out}/friedman.csv', index=False)
    R = pd.concat(rk, axis=1); R['mean_rank'] = R.mean(1); R.sort_values('mean_rank').to_csv(f'{a.out}/ranks_auroc.csv')
    pd.concat(pw).to_csv(f'{a.out}/pairwise.csv', index=False)
    print(pd.DataFrame(fr).to_string(index=False)); print(R.sort_values('mean_rank').round(2).to_string())
