#!/usr/bin/env bash
# Re-run the whole walk-forward backtest. Data: data/raw (football-data.co.uk, see data/SOURCES.md).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # important: avoids thread oversubscription (100x slower otherwise)
python3 run_grid.py          # ~15 s on 8 cores; skips configs already in results/preds
python3 evaluate.py          # ~40 s -> results/results.json, grid_tuning.csv, bets/, odds_anomalies_skipped.csv
python3 summarize.py > /dev/null   # -> results/SUMMARY.md
python3 sandbox_compare.py   # fsys compare-models in results/backtest_SANDBOX.db (never the live DB)
