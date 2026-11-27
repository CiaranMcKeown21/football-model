# Walk-forward (out-of-sample) backtest of the DS Dixon-Coles model

Paper research only. Built 2026-11-27 for Experiment 1.

## What it does
- `dcwf.py`: the DS-v0.1 model (same likelihood, ridge and promoted-team prior as `data-scientist/model/dc_model.py`), plus switches for half-life, home-advantage mode (fitted / shrunk / fixed at the long-run h0) and rho (fitted / 0). Reproduces DS-v0.1's published Forest v Chelsea 52.0/23.8/24.1.
- `run_grid.py`: for every match from 2022-23 to 23 Nov 2026, refits **weekly using only matches dated before that week** and predicts that week. Grid: half-life 60/92/180/365 d × HA fitted/shrunk50/fixed × rho fitted/0 × ridge 1/3/10 (72 configs, alpha = 0.5). xG exists only in 2026-27, so alpha 1.0 / 0.0 is run on 2026-27 only.
- `evaluate.py`:
  - picks the config by 1X2 log loss on the **tuning slice** (2022-23 to 2024-25, n = 1,140)
  - picks the model/market blend weight on the tuning slice
  - scores baseline vs chosen config **once** on the untouched **test slice** (2025-26 plus 2026-27 to date, n = 490)
  - outputs: log loss, Brier (1X2 and O/U 2.5), calibration bins and slope, the margin-free market, flat £10 betting at average opening, Betfair opening (5% commission) and average closing prices for 1X2 / O/U 2.5 / AH, CLV, "tonight-style" games, and 2,000× bootstrap 95% CIs
  - odds with an implausible overround (outside 0.97–1.15) are skipped and listed in `results/odds_anomalies_skipped.csv`. These are 10 garbage AH prices on 29–30 Nov 2025 in the source CSV.
- `sandbox_compare.py`: loads the test-slice predictions into a separate sandbox DB and runs `fsys.compare_models`.
- `summarize.py` writes `results/SUMMARY.md`.
- Re-run everything with `./run_all.sh`.

## Caveats
- Kickoffs are stored as the match date in the sandbox. Each prediction is timestamped at 00:00Z on the first day of its week, which is before every match in that week.
- "Opening" means football-data's pre-closing odds, collected Friday or Tuesday afternoon.
- Pinnacle closing odds are present for only 210 of the test matches (2025-26), so the average closing price is the main benchmark.
- AH EV is computed from the model score matrix. AH blending is done on EV, not on probabilities.
