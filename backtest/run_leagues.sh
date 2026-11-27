#!/usr/bin/env bash
# Re-run the La Liga / Serie A / Ligue 1 walk-forward backtest (data: data/raw/{SP1,I1,F1}_*.csv, see data/SOURCES.md).
# Needs the PL grid in results/preds (./run_all.sh) for the global-vs-per-league comparison.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 run_leagues.py            # ~30 s on 8 cores; 72 configs x 3 leagues -> results/leagues/<CODE>/preds
python3 evaluate_leagues.py       # ~1 min -> results/leagues/<CODE>/results.json, global.json, bets/, ah_lines_test_*.csv
python3 summarize_leagues.py > /dev/null   # -> results/leagues/SUMMARY.md
