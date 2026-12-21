"""Builds the Markdown tables used in the manuscript from the result files, so that every number in the paper comes
from the saved results. Writes paper/tables_md/*.md."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from cgbench.stats import load, summary, MAIN, ORDER, friedman, pairwise, pivot
from cgbench.data import describe
from cgbench import run as R
from cgbench.models import build, n_params

OUT = os.path.join(os.path.dirname(__file__), '..', 'tables', 'paper'); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(os.path.dirname(__file__), '..', 'results')
EXTRA = os.path.join(os.path.dirname(__file__), '..', 'results_extra')
DSN = {'THOR': 'Thoracic Surgery', 'WDBC': 'WDBC', 'COIM': 'Coimbra', 'CCRF': 'Cervical (CCRF)'}
DS_ORDER = ['THOR', 'WDBC', 'COIM', 'CCRF']


def md(df, widths=None):
    cols = list(df.columns)
    sep = ['-' * (w or 3) for w in (widths or [3] * len(cols))]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(sep) + '|']
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    return '\n'.join(lines)


def w(name, text):
    open(f'{OUT}/{name}.md', 'w').write(text + '\n')


df = load(RES); s = summary(df)

# Table 1 - data sets
d = describe()
t1 = pd.DataFrame({'Data set': d.dataset, 'Patients': d.n, 'Features': d.features,
                   'Positive class (%)': [f'{p} ({r} %)' for p, r in zip(d.positives, d.positive_rate)],
                   'Missing cells': d.missing_cells,
                   'Prediction target': ['lung cancer: death within 1 year after lung resection',
                                         'breast cancer: malignant fine-needle aspirate',
                                         'breast cancer: patient vs healthy control (blood tests)',
                                         'cervical cancer: positive biopsy']})
w('table1', md(t1))

# Table 2 - parameters (selected hidden size, most frequent over THOR folds; 22 input features)
rows = []
for m in [x for x in ORDER if x in R.NEURAL and x != 'GT-TConv (transductive)']:
    hs = df[(df.dataset == 'THOR') & (df.model == m)].hp.apply(lambda h: h['hidden'])
    h = int(hs.mode()[0])
    attn = {'MLP': 'none', 'FT-Transformer': 'over the features of one patient', 'GE-MLP': 'none (mean of k-NN)',
            'GCN': 'none (fixed normalised weights)', 'GraphSAGE': 'none (mean)', 'GAT': 'additive, k-NN neighbours',
            'GT-TConv': 'dot-product, k-NN neighbours', 'GT-kNN': 'dot-product, self + k-NN training patients',
            'GT-random': 'dot-product, self + k random training patients', 'GT-global': 'dot-product, self + all training patients',
            'GT-self': 'self only'}[m]
    layers = {'MLP': '2 linear', 'FT-Transformer': 'tokenizer + 2 transformer', 'GE-MLP': '2 linear',
              'GCN': '2 GCNConv', 'GraphSAGE': '2 SAGEConv', 'GAT': '2 GATConv (4 heads, 1 head)',
              'GT-TConv': '2 TransformerConv (4 heads, 1 head)'}.get(m, 'input + 2 GT layers (4 heads)')
    rows.append({'Model': m, 'Layers': layers, 'Attention': attn, 'Hidden size': h,
                 'Parameters (THOR)': f'{n_params(build(m, 22, h, .5)):,}'})
w('table2', md(pd.DataFrame(rows)))

# Table 3 - grids
grid_txt = {
    'Logistic Regression': 'C in {0.01, 0.1, 1, 10}', 'SVM (RBF)': 'C in {0.1, 1, 10, 100}, gamma = scale',
    'k-NN classifier': 'k in {5, 11, 21, 31}', 'Random Forest': '300 trees; max depth in {none, 4, 8} x min leaf in {1, 5}',
    'XGBoost': 'depth in {2, 4, 6} x learning rate in {0.05, 0.1}; <= 500 trees, early stopping 30',
    'CatBoost': 'depth in {4, 6} x learning rate in {0.05, 0.1}; <= 500 trees, early stopping 30',
    'MLP, GE-MLP': 'learning rate in {0.001, 0.01} x hidden in {128, 256}; dropout 0.5',
    'FT-Transformer': 'learning rate in {0.001, 0.003} x width in {32, 64}; dropout 0.2',
    'GCN, GraphSAGE, GAT, GT-TConv': 'learning rate in {0.001, 0.01} x hidden in {64, 128}; dropout 0.5',
    'GT-self/random/kNN/global': 'learning rate in {0.001, 0.01} x hidden in {64, 128}; dropout 0.2',
    'All neural models': 'Adam, weight decay 1e-4, full batch, <= 300 epochs, early stopping on validation loss (patience 40)',
    'Graph': 'k = 8 nearest training patients, Euclidean distance on standardised features',
    'Selection': 'highest validation AUROC (validation loss breaks ties), separately in every outer fold'}
w('table3', md(pd.DataFrame({'Model': list(grid_txt), 'Search space / setting': list(grid_txt.values())})))

# Results tables per data set (THOR in the main text, the others in the supplement)
def gmean_prev(dset, model):
    """G-mean (sqrt(sensitivity * specificity)) with the decision threshold set to the positive rate of the training
    part of each fold - a threshold that uses no test information. Mean over the 15 test folds."""
    from cgbench.data import LOADERS
    _, y, _ = LOADERS[dset]()
    out = []
    for l in open(f'{RES}/{dset}_folds.jsonl'):
        r = json.loads(l)
        if r['model'] != model:
            continue
        ti = np.array(r['test_idx']); p = np.array(r['prob'])
        tr = np.setdiff1d(np.arange(len(y)), ti); thr = y[tr].mean()
        yt = y[ti]; pr = (p >= thr).astype(int)
        se = (pr[yt == 1] == 1).mean(); sp = (pr[yt == 0] == 0).mean()
        out.append((np.sqrt(se * sp), se, sp))
    return np.array(out).mean(0)


GM_THOR = {m: gmean_prev('THOR', m) for m in ORDER}
for k, dset in enumerate(DS_ORDER):
    g = s[s.dataset == dset].set_index('model')
    models = [m for m in ORDER if m in g.index]
    best = {c: g.loc[[m for m in models if m in MAIN], c].idxmax() for c in
            ['auroc', 'auprc', 'accuracy', 'balanced_accuracy', 'f1', 'mcc']}
    best['brier'] = g.loc[[m for m in models if m in MAIN], 'brier'].idxmin()
    def cell(m, c):
        t = f'{g.loc[m, c]:.3f}'
        return f'**{t}**' if best.get(c) == m else t
    rows = []
    for m in models:
        rows.append({'Model': m + (' *' if m == 'GT-TConv (transductive)' else ''),
                     'AUROC': cell(m, 'auroc'), '95 % CI': f"{g.loc[m, 'auroc_lo']:.3f}-{g.loc[m, 'auroc_hi']:.3f}",
                     'AUPRC': cell(m, 'auprc'),
                     'Acc.': cell(m, 'accuracy'), 'Bal. acc.': cell(m, 'balanced_accuracy'),
                     'Prec.': f"{g.loc[m, 'precision']:.3f}", 'Recall': f"{g.loc[m, 'recall']:.3f}",
                     'F1': cell(m, 'f1'), 'MCC': cell(m, 'mcc'), 'Brier': cell(m, 'brier')})
        if dset == 'THOR':
            gmv = GM_THOR[m]; bestg = max(GM_THOR[x][0] for x in MAIN)
            rows[-1].pop('Prec.'); rows[-1].pop('F1'); rows[-1].pop('Bal. acc.')
            t = f'{gmv[0]:.3f}'
            rows[-1]['G-mean †'] = f'**{t}**' if abs(gmv[0] - bestg) < 1e-12 else t
            rows[-1]['Sens. †'] = f'{gmv[1]:.3f}'; rows[-1]['Spec. †'] = f'{gmv[2]:.3f}'
    wd = [16, 10, 13, 10, 8, 9, 9, 8, 10, 8, 8] if dset == 'THOR' else [15, 10, 13, 10, 8, 9, 8, 9, 7, 8, 8]
    w(f'results_{dset}', md(pd.DataFrame(rows), wd))

# Compact cross-data-set table: AUROC (95 % CI) and mean rank
ranks = {}
fr = []
for dset in DS_ORDER:
    f, r = friedman(df, dset, 'auroc')
    ranks[dset] = r
    fr.append((dset, f))
Rk = pd.DataFrame(ranks)[DS_ORDER]
rows = []
for m in MAIN:
    row = {'Model': m}
    for dset in DS_ORDER:
        g = s[(s.dataset == dset) & (s.model == m)].iloc[0]
        best = s[(s.dataset == dset) & s.model.isin(MAIN)].auroc.max()
        v = f"{g.auroc:.3f} ({g.auroc_lo:.3f}-{g.auroc_hi:.3f})"
        row[DSN[dset]] = f'**{v}**' if abs(g.auroc - best) < 1e-12 else v
    row['Mean rank'] = f'{Rk.loc[m].mean():.1f}'
    rows.append(row)
w('auroc_all', md(pd.DataFrame(rows), [18, 20, 20, 20, 20, 8]))
Rk['Mean'] = Rk.mean(1)
Rk.round(3).to_csv(f'{OUT}/ranks.csv')

# Friedman test and transductive-minus-inductive difference, one row per data set
rows = []
for dset, f in fr:
    Q = pairwise(df, dset, 'GT-TConv (transductive)', ['GT-TConv']).iloc[0]
    rows.append({'Data set': DSN[dset], 'Friedman chi2 (16 df)': f'{f["chi2"]:.1f}', 'Friedman p': f'{f["p"]:.2g}',
                 'Nemenyi CD': f'{f["cd"]:.2f}',
                 'Transductive minus inductive AUROC (GT-TConv)': f'{Q["diff"]:+.3f} (p = {Q.p_corrected_t:.2f})'})
w('friedman', md(pd.DataFrame(rows)))

# Pairwise: GT-kNN vs others (full table to CSV; selected rows, wide format, in the paper)
rows = []
for dset in DS_ORDER:
    P = pairwise(df, dset, 'GT-kNN', [m for m in MAIN if m != 'GT-kNN'])
    for _, r in P.iterrows():
        rows.append({'Data set': dset, 'GT-kNN minus': r.model, 'Delta AUROC': f'{r["diff"]:+.4f}',
                     'p (corrected t)': f'{r.p_corrected_t:.3f}', 'p Holm (corr. t)': f'{r.p_holm_t:.3f}',
                     'p Holm (Wilcoxon)': f'{r.p_holm_wilcoxon:.3f}'})
pw = pd.DataFrame(rows)
pw.to_csv(f'{OUT}/pairwise_gtknn.csv', index=False)
w('pairwise_full', md(pw))
sel = ['Logistic Regression', 'Random Forest', 'XGBoost', 'CatBoost', 'MLP', 'FT-Transformer', 'GT-TConv',
       'GT-self', 'GT-random', 'GT-global']
rows = []
for m in sel:
    row = {'GT-kNN minus': m}
    for dset in DS_ORDER:
        r = pw[(pw['Data set'] == dset) & (pw['GT-kNN minus'] == m)].iloc[0]
        row[DSN[dset]] = f"{float(r['Delta AUROC']):+.3f} ({float(r['p Holm (corr. t)']):.2f})"
    rows.append(row)
w('pairwise_gtknn', md(pd.DataFrame(rows)))

# Published results versus this study
pub = []
gm = {m: GM_THOR[m] for m in MAIN}
bm = max(gm, key=lambda m: gm[m][0])
pub.append({'Data set': 'Thoracic Surgery', 'Published result': 'boosted SVM, G-mean 0.657 [83, 85]',
            'This study': f'best G-mean {gm[bm][0]:.3f} ({bm}); GT-kNN {gm["GT-kNN"][0]:.3f}; threshold = training positive rate'})
g = s[(s.dataset == 'WDBC') & s.model.isin(MAIN)].set_index('model')
bw = g.accuracy.idxmax()
pub.append({'Data set': 'WDBC', 'Published result': 'linear-programming classifier on 3 features, 10-fold CV accuracy 0.975 [77]',
            'This study': f'best accuracy {g.accuracy.max():.3f} ({bw}); GT-kNN {g.loc["GT-kNN", "accuracy"]:.3f}'})
g = s[(s.dataset == 'COIM') & s.model.isin(MAIN)].set_index('model')
bc = g.auroc.idxmax()
pub.append({'Data set': 'Coimbra', 'Published result': 'SVM on 4 variables, AUROC 95 % CI 0.87-0.91; sensitivity 0.82-0.88, specificity 0.85-0.90 [84]',
            'This study': f'best AUROC {g.auroc.max():.3f} ({g.loc[bc, "auroc_lo"]:.3f}-{g.loc[bc, "auroc_hi"]:.3f}), {bc}, sensitivity {g.loc[bc, "recall"]:.3f}, specificity {g.loc[bc, "specificity"]:.3f}; GT-kNN {g.loc["GT-kNN", "auroc"]:.3f}'})
pub.append({'Data set': 'Cervical (CCRF)', 'Published result': 'results published with the screening-test variables (not comparable) [78]',
            'This study': 'screening-test variables excluded; no comparable published value'})
w('published', md(pd.DataFrame(pub)))
json.dump({m: list(map(float, v)) for m, v in gm.items()}, open(f'{OUT}/thor_gmean.json', 'w'), indent=1)

p = f'{EXTRA}/ksens.jsonl'
if os.path.exists(p):
    q = pd.DataFrame([json.loads(l) for l in open(p)])
    q = q[q.get('dataset', 'WDBC') == 'WDBC'] if 'dataset' in q else q
    base = df[(df.dataset == 'WDBC') & (df.repeat == 0) & df.model.isin(q.model.unique())][['model', 'fold', 'auroc']].assign(k=8)
    q = pd.concat([q[['model', 'fold', 'auroc', 'k']], base])
    t = q.groupby(['model', 'k']).auroc.mean().unstack().map(lambda v: f'{v:.3f}')
    t.columns = [f'k = {c}' for c in t.columns]
    w('ksens', md(t.reset_index().rename(columns={'model': 'Model'})))
print('written', sorted(os.listdir(OUT)))
