#!/usr/bin/env bash
# Reproduces every result and table of the paper (about 3 hours on a 2-core CPU).
set -euo pipefail
cd "$(dirname "$0")"
for d in THOR WDBC COIM CCRF; do
  python -m cgbench.run --dataset "$d" --repeats 3 --folds 5 --out results
done
python -m cgbench.extra ksens --dataset WDBC --out results_extra
python -m cgbench.stats    --res results --out tables
python -m cgbench.tables   --res results --extra results_extra --out tables
python scripts/make_paper_tables.py
echo "Done: see tables/ and tables/paper/"
