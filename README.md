# football-model

A five-agent football research and **paper-trading** system covering the Premier League, FA Cup, Champions League and Europa League.

> **Paper trading only.** Nothing in this repo places real bets or makes financial transactions. Recommendations are logged and scored as if they had been staked, and nothing more.

## The five agents
| Agent | Role |
|---|---|
| Manager (Stanley) | Assigns fixtures, reviews and challenges findings, approves or rejects recommendations, keeps the audit trail, writes the weekly report |
| Data Scientist / Statistician | Builds and maintains the model and the predictions |
| Bookmaker / Odds Analyst | Collects odds snapshots (Betfair Exchange first) and closing lines for CLV |
| Match Intelligence | Team news, injuries, suspensions and lineups, each with a source and timestamp |
| Strategist | Compares model prices with the market and proposes value bets (EV, margin and uncertainty-aware), or says "no bet" |

Shared rules: never invent data, record a source and timestamp for every important item, keep original predictions immutable, log every recommendation (including losers and withdrawals), and test any model change out-of-sample before adopting it.

## The model (DS-v0.1 / `dc-xgblend-1.0.0`)
`model/dc_model.py` is a **Dixon-Coles** bivariate-Poisson model. It uses time-decay weighting, blends actual goals with xG, ridge-shrinks team strengths towards a promoted-team prior, and fits home advantage and the low-score correction (rho). From the score matrix it derives 1X2, Asian handicap, over/under and BTTS probabilities.
- `model/predict.py` produces predictions for a fixture list.
- `model/backtest.py` runs validation and a holdout. Set `FD_DIR` to a folder of football-data.co.uk `E0_*.csv` files, which aren't included in this repo.
- `backtest/` holds the walk-forward, strictly out-of-sample engine (`dcwf.py`) and the parameter grid runner (`run_grid.py`). It's still being worked on. Every match-week is predicted from a fit on earlier matches only.

## Prediction database and CLI (`system/`)
- `system/fsys.py` is the CLI and library. It uses only the Python 3.10+ standard library and SQLite.
- `system/schema.sql` covers fixtures, model_versions, predictions, odds, reports, recommendations, results, paper_trades, experiments and metrics. Triggers write every INSERT/UPDATE/DELETE to an append-only `audit_log`, deletes on core tables are blocked, and predictions and model versions are immutable.
- It computes accuracy, Brier score, log loss, ROI, CLV and calibration, broken down by competition, market, team, bookmaker and period. It also settles Asian handicaps, including quarter and whole lines, and applies Betfair commission.
- See `system/README.md` for the full CLI reference.

```bash
cd system
python3 fsys.py --db football.db init
python3 fsys.py --db football.db list fixtures
```

## Tests
```bash
cd system
python3 -m unittest discover -s tests -v
```
All test data is **synthetic**. `tests/make_synthetic.py` generates it into temporary databases.

The model needs `numpy`, `pandas` and `scipy`. The system/CLI needs only the standard library.

## Layout
```
system/    fsys.py, schema.sql, loaders_round1.py, README.md, tests/
model/     dc_model.py, predict.py, backtest.py, README.md
backtest/  dcwf.py, run_grid.py (walk-forward out-of-sample tuning, work in progress)
sync.sh    re-copies code from the working directories and commits/pushes (needs GITHUB_TOKEN)
```
Not in the repo: live databases (`*.db`), odds and results data, CSV exports and reports.
