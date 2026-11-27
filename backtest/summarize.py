"""Print a compact markdown summary of results/results.json -> results/SUMMARY.md"""
import json, os
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.json")))
def f(t, pct=False, d=4):
    if not isinstance(t, list): return str(t)
    m, lo, hi = t
    return f"{m*100:+.1f}% [{lo*100:+.1f}, {hi*100:+.1f}]" if pct else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
L = [f"# Walk-forward backtest summary", f"Selection (tuning slice only): {R['selection']}", f"Test n = {R['test_n']} matches", "",
     "## Test slice probability metrics (95% bootstrap CI)", "| model | 1X2 log loss | 1X2 Brier | O/U2.5 Brier | calib slope (home) |", "|---|---|---|---|---|"]
for k, v in R["test_table"].items():
    L.append(f"| {k} | {f(v['ll'])} | {f(v['brier'])} | {f(v['brier_ou'])} | {v['slope_home']:.2f} |")
L += ["", "## Paired differences on test (negative = first is better)"] + [f"- {k}: {f(v)}" for k, v in R["paired_diffs"].items()]
L += ["", "## Does the model add information to the CLOSING market? (blend w*model+(1-w)*close minus close, log loss)"] + [f"- w={k}: {f(v)}" for k, v in R["model_adds_to_closing"].items()]
p = R["pinnacle_2526"]; L += ["", f"## vs Pinnacle close (2025-26, n={p['n']})", f"- baseline - Pinnacle: {f(p['baseline_minus_pinnacle'])}", f"- best - Pinnacle: {f(p['best_minus_pinnacle'])}"]
L += ["", "## Betting simulation on test (flat GBP10, one bet per match per market)", "| strategy | n | P&L GBP | ROI (95% CI) | CLV (95% CI) | beat close |", "|---|---|---|---|---|---|"]
for k, v in R["betting_test"].items():
    if v["n"] == 0: L.append(f"| {k} | 0 | - | - | - | - |"); continue
    L.append(f"| {k} | {v['n']} | {v['pnl']:+.0f} | {f(v['roi'], True)} | {f(v['clv'], True)} | {v['beat_close']:.0%} |")
    for mk, s in v.get("by_market", {}).items():
        if s["n"]: L.append(f"| &nbsp;&nbsp;{mk} | {s['n']} | {s['pnl']:+.0f} | {f(s['roi'], True)} | {f(s['clv'], True)} | {s['beat_close']:.0%} |")
L += ["", "## Tonight-style games (model home prob >= close-market home prob + gap), full holdout 2022-23..now", "| set | n | model pH | open mkt pH | close mkt pH | actual H | ROI back home @avg open | ROI @BF open (n) | CLV | LL model | LL close |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, v in R["tonight_style"].items():
    L.append(f"| {k} | {v['n']} | {v['mean_model_pH']:.3f} | {v['mean_open_mkt_pH']:.3f} | {v['mean_close_mkt_pH']:.3f} | {v['actual_home_win']:.3f} | {f(v['roi_back_home_avg_open'], True)} | {f(v['roi_back_home_bf_open'], True)} ({v['n_bf']}) | {f(v['clv_back_home'], True)} | {v['ll_model']:.4f} | {v['ll_close']:.4f} |")
L += ["", "## Disagreement with closing market (test)"] + [f"- {k}: {v}" for k, v in R["disagreement"].items()]
L += ["", "## xG weight (alpha), 2026-27 Sep-Nov only, exploratory (small n)"] + [f"- {r['config']} alpha={r['alpha']} n={r['n']}: LL {f(r['ll'])} (close mkt {r['close_ll']:.4f})" for r in R["alpha_2627"]]
L += ["", "## Calibration on test (all 1X2 selections pooled): bin, n, mean pred, observed"]
for k, rows in R["calibration"].items():
    L.append(f"- {k}: " + "; ".join(f"{b} n={n} {p:.2f}->{o:.2f}" for b, n, p, o in rows))
L += ["", f"## Tonight NFO v CHE: baseline {R['tonight_base']}", f"best {R['tonight_best']}"]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "SUMMARY.md"), "w").write("\n".join(L)); print("\n".join(L))
