# Graph transformers versus tuned tabular models for cancer prediction

Code, data and results for the paper

> **Graph transformers versus tuned tabular models for cancer prediction: a leakage-free benchmark on lung, breast and
> cervical cancer data.** *Authors, journal and DOI to be added after acceptance.*

Every number and table in the paper is produced by this repository from the saved per-fold predictions in
`results/`.

## What the study does

17 models are compared for binary cancer prediction on four standard UCI data sets with 3 x 5-fold stratified
cross-validation, an inner validation split for tuning and early stopping, and significance tests (Friedman,
Nemenyi, Nadeau-Bengio corrected t-test, Wilcoxon, Holm).

| Group | Models |
|---|---|
| Classical and tree ensembles | Logistic regression, SVM (RBF), k-NN, random forest, XGBoost, CatBoost |
| Tabular neural networks | MLP, FT-Transformer |
| Message-passing graph networks | GE-MLP, GCN, GraphSAGE, GAT, GT-TConv (TransformerConv) |
| Graph transformer with controlled attention scope | GT-self, GT-random, GT-kNN (proposed), GT-global |
| Sensitivity analysis | GT-TConv with a transductive graph (test patients in the graph) |

The patient graph is **leakage-free**: it is built inside each training fold, and edges always start at training
patients, so test patients never send information to other patients.

## Main result (test AUROC, mean over 15 folds)

| Data set | Best model | GT-kNN (proposed) |
|---|---|---|
| Thoracic Surgery (lung cancer, n = 470) | Logistic regression 0.669 | 0.629 |
| Wisconsin Diagnostic Breast Cancer (n = 569) | MLP 0.994 | 0.986 |
| Breast Cancer Coimbra (n = 116) | CatBoost 0.837 | 0.806 |
| Cervical Cancer Risk Factors (n = 835) | Random forest 0.688 | 0.638 |

No graph model was significantly better than any tabular baseline on any data set (Holm-adjusted corrected t-test).
Full tables: `tables/paper/`.

## Repository structure

```
cgbench/                 Python package
  data.py                loaders for the four data sets
  preprocess.py          fold-wise imputation and scaling; leakage-free and transductive k-NN graphs
  models.py              MLP, FT-Transformer, GE-MLP, GCN, GraphSAGE, GAT, GT-TConv, controlled-scope graph transformer
  run.py                 cross-validation, hyper-parameter grid, training, test scoring (writes results/*.jsonl)
  metrics.py             AUROC, AUPRC, accuracy, precision, recall, specificity, F1, MCC, Brier
  stats.py               mean, 95 % CI, Friedman, Nemenyi CD, corrected t-test, Wilcoxon, Holm
  tables.py              result tables as CSV (tables/)
  extra.py               sensitivity to the number of neighbours k
scripts/
  download_data.py       downloads the data from the UCI repository and checks MD5 checksums
  make_paper_tables.py   builds the exact tables of the paper (tables/paper/)
data/                    the three UCI data files used (WDBC is loaded from scikit-learn)
results/                 one JSON line per (data set, model, repeat, fold): settings, metrics, test predictions
results_extra/           k-sensitivity results
tables/                  generated tables (tables/paper/: the tables of the paper)
reproduce.sh             runs everything
```

## Installation

Tested with Python 3.13 on Linux (x86_64, CPU only). Python 3.11 or newer should work.

```bash
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions used. No GPU is needed.

## Data

All data sets are public and come from the UCI Machine Learning Repository (CC BY 4.0). The files used are included
in `data/`; see `data/README.md` for sources, citations and checksums. To download them again:

```bash
python scripts/download_data.py
```

## Reproducing the paper

Everything (about 3 hours on a 2-core CPU):

```bash
bash reproduce.sh
```

Only the tables from the saved results (about 1 minute):

```bash
python -m cgbench.stats    --res results --out tables
python -m cgbench.tables   --res results --extra results_extra --out tables
python scripts/make_paper_tables.py
```

Runs are resumable: finished (model, repeat, fold) entries in `results/*.jsonl` are skipped. Random seeds are fixed
per fold and all runs are single-threaded, so repeated runs give the same selected settings; small floating-point
differences between machines are possible.

| Paper item | Produced by | Output |
|---|---|---|
| Table 2 (data sets) | `scripts/make_paper_tables.py` | `tables/paper/table1.md` |
| Table 3 (parameters), Table 4 (grids) | `scripts/make_paper_tables.py` | `tables/paper/table2.md`, `table3.md` |
| Table 5 (AUROC, all data sets) | `scripts/make_paper_tables.py` | `tables/paper/auroc_all.md` |
| Table 6 (Thoracic Surgery, all metrics) | `scripts/make_paper_tables.py` | `tables/paper/results_THOR.md` |
| Table 7 (Friedman, transductive) | `scripts/make_paper_tables.py` | `tables/paper/friedman.md` |
| Table 8 (GT-kNN pairwise tests) | `scripts/make_paper_tables.py` | `tables/paper/pairwise_gtknn.md` |
| Table 9 (published results) | `scripts/make_paper_tables.py` | `tables/paper/published.md` |
| Supplementary Tables S1-S5 | `scripts/make_paper_tables.py` | `tables/paper/results_*.md`, `pairwise_full.md`, `ksens.md` |

## Running a single experiment

```bash
python -m cgbench.run --dataset THOR --repeats 3 --folds 5 --out results            # all models
python -m cgbench.run --dataset COIM --repeats 3 --folds 5 --out results --models GT-kNN CatBoost
```

Data set keys: `THOR` (Thoracic Surgery), `WDBC`, `COIM` (Coimbra), `CCRF` (Cervical Cancer Risk Factors).

## Citation

If you use this code, please cite the paper (reference to be added after publication).

## License

Code: MIT License (see `LICENSE`). Data: the UCI data sets keep their original CC BY 4.0 licence; cite the original
data sources listed in `data/README.md`.
