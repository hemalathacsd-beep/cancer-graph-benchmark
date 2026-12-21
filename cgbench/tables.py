"""Tables of the revised manuscript (CSV + Markdown), computed from the saved results.
Usage: python -m cgbench.tables --res results --extra results_extra --out tables"""
import argparse, json, os
import numpy as np
import pandas as pd
from .data import describe
from .stats import load, summary, MAIN, ORDER
from . import run as R
from .models import build, n_params
from .data import LOADERS


def fmt(m, lo, hi, pct=False):
    f = 100 if pct else 1
    return f'{m*f:.2f} ({lo*f:.2f}-{hi*f:.2f})' if pct else f'{m:.3f} ({lo:.3f}-{hi:.3f})'


def main(res, extra, out):
    os.makedirs(out, exist_ok=True)
    describe().to_csv(f'{out}/table1_datasets.csv', index=False)
    df = load(res); s = summary(df)
    # parameter counts: most frequently selected hidden size per model on THOR (22 input features)
    rows = []
    sel = df[df.dataset == 'THOR']
    for m in [x for x in ORDER if x in R.NEURAL]:
        hs = sel[sel.model == m].hp.apply(lambda h: h['hidden'])
        h = int(hs.mode()[0]) if len(hs) else 64
        S = 22
        rows.append(dict(model=m, hidden=h, params_THOR=n_params(build(m, S, h, .5))))
    pd.DataFrame(rows).to_csv(f'{out}/table2_params.csv', index=False)
    for d in s.dataset.unique():
        t = s[s.dataset == d].copy()
        keep = ['model', 'auroc', 'auroc_lo', 'auroc_hi', 'auprc', 'accuracy', 'balanced_accuracy', 'precision',
                'recall', 'f1', 'mcc', 'brier', 'seconds']
        t[keep].to_csv(f'{out}/results_{d}.csv', index=False)
    p = f'{extra}/prior_protocol.jsonl'
    if os.path.exists(p):
        q = pd.DataFrame([json.loads(l) for l in open(p)])
        q.groupby('model')[['accuracy', 'precision', 'recall', 'f1', 'auroc']].agg(['mean', 'std', 'min', 'max']).to_csv(
            f'{out}/prior_protocol.csv')
    print('tables written to', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results'); ap.add_argument('--extra', default='results_extra')
    ap.add_argument('--out', default='tables')
    a = ap.parse_args(); main(a.res, a.extra, a.out)
