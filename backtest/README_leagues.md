# Walk-forward backtest: La Liga, Serie A, Ligue 1

Paper research only. Built 2026-11-27. Extends the PL backtest (README.md) without changing it.

- `leagues.py`: loader for any football-data division (`SP1`, `I1`, `F1`, `E0`) and the AH fair line
  (the quarter line where the home side's commission-free expected return at 2.00 is closest to zero, with ties going to the line nearer 0, the same definition as `../ahline.py`).
- `run_leagues.py`: the same 72-config grid as `run_grid.py` (half-life 60/92/180/365 x HA fitted/shrunk50/fixed x rho fitted/0 x ridge 1/3/10, alpha 0.5).
  It uses the same `dcwf.walk_forward` engine, so each week is fitted only on matches dated before that week, and it has a per-league promoted-team prior and a per-league long-run home advantage h0.
- `evaluate_leagues.py`: reuses `evaluate.py`'s scoring, odds sanity rule and betting simulation.
  - The config and blend weight are chosen on 2022-23 to 2024-25 only, and 2025-26 plus 2026-27 to date is scored once.
  - It adds AH line accuracy against the market closing AH line `AHCh`.
  - It adds a global-versus-per-league check that includes the PL from `results/preds`.
- `summarize_leagues.py` writes `results/leagues/SUMMARY.md`. Re-run everything with `./run_leagues.sh`.

Caveats are the same as for the PL. "Opening" means football-data's pre-closing odds. Betfair Exchange columns exist only from 2025-26, so all Betfair rows are from the test slice. xG exists only in 2026-27.
