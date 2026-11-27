"""Write results/leagues/SUMMARY.md from results/leagues/<CODE>/results.json and global.json."""
import json, os
import dcwf, leagues
ROOT = os.path.join(dcwf.HERE, "results", "leagues")
G = json.load(open(os.path.join(ROOT, "global.json")))
R = {c: json.load(open(os.path.join(ROOT, c, "results.json"))) for c in ["SP1", "I1", "F1"]}
R["E0"] = json.loads(json.dumps(G["E0_reference"], default=str))
def f(t, pct=False, d=4):
    if not isinstance(t, list) or t[0] is None or t[0] != t[0]: return "-"
    m, lo, hi = t
    return f"{m*100:+.1f}% [{lo*100:+.1f}, {hi*100:+.1f}]" if pct else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
L = ["# Walk-forward backtest: La Liga, Serie A, Ligue 1 (PL shown for reference)",
     "Tuning 2022-23..2024-25 (config + blend weight chosen here only); test 2025-26 + 2026-27 to 23 Nov 2026, scored once. 95% bootstrap CIs (2,000x).", ""]
L += ["## Headline (test slice)", "| league | n test | DS:v0.1 LL | best LL | closing mkt LL | best - close LL | slope home (v0.1 / best / close) | blend w | AH line MAE best (goals) | AH bias best |", "|---|---|---|---|---|---|---|---|---|---|"]
for c, r in R.items():
    t = r["test_table"]; k = list(t)
    a = r["ah_line_accuracy"]["best"]
    L.append(f"| {r['league']} | {r['test_n']} | {t[k[0]]['ll'][0]:.4f} | {t[k[1]]['ll'][0]:.4f} | {t[k[4]]['ll'][0]:.4f} | {f(r['paired_diffs']['best - closing (LL)'])} | "
             f"{t[k[0]]['slope_home']:.2f} / {t[k[1]]['slope_home']:.2f} / {t[k[4]]['slope_home']:.2f} | {r['blend_w']} | {a['mae_vs_close'][0]:.3f} | {a['bias_vs_close'][0]:+.3f} |")
for c, r in R.items():
    L += ["", f"## {r['league']} ({c})", f"- best settings (tuning): `{r['best_config']}`; tuning n={r['tune_n']}; tuning LL best {r['tuning_best']['ll']:.4f} vs DS:v0.1 {r['tuning_baseline']['ll']:.4f}",
          f"- blend weight chosen on tuning (model share vs opening market): {r['blend_w']}  ({', '.join(f'w={b['w']}: {b['ll']:.4f}' for b in r['tuning_blend'])})",
          f"- odds anomalies skipped: {r['n_odds_anomalies']}; matches dropped for missing/implausible 1X2 odds: {r.get('n_dropped_bad_or_missing_1x2')}",
          f"- home advantage (exp h): DS:v0.1 fitted {r['home_advantage']['fitted_dsv01_tune']:.3f} (tune) / {r['home_advantage']['fitted_dsv01_test']:.3f} (test); long-run h0 {r['home_advantage']['longrun_h0_tune']:.3f} / {r['home_advantage']['longrun_h0_test']:.3f}; actual home/away goal ratio on test {r['home_advantage']['actual_home_goal_ratio_test']:.3f}",
          "", "| model | 1X2 log loss | 1X2 Brier | O/U2.5 Brier | slope home | slope pooled |", "|---|---|---|---|---|---|"]
    for k, v in r["test_table"].items():
        L.append(f"| {k} | {f(v['ll'])} | {f(v['brier'])} | {f(v['brier_ou'])} | {v['slope_home']:.2f} | {v['slope_pooled']:.2f} |")
    L += ["", "Paired differences (negative = first better): " + "; ".join(f"{k}: {f(v)}" for k, v in r["paired_diffs"].items()),
          "Model added to CLOSING market (w*model + (1-w)*close minus close, LL): " + "; ".join(f"w={k}: {f(v)}" for k, v in r["model_adds_to_closing"].items()),
          "", "Flat GBP10, EV>5%, one bet per match per market (bf_open = Betfair Exchange pre-closing odds, 5% commission; test slice)",
          "| strategy | market | n | P&L GBP | ROI | CLV | beat close |", "|---|---|---|---|---|---|---|"]
    for k, v in r["betting_test"].items():
        for mk, s in v.get("by_market", {}).items():
            if s["n"]: L.append(f"| {k} | {mk} | {s['n']} | {s['pnl']:+.0f} | {f(s['roi'], True)} | {f(s['clv'], True)} | {s['beat_close'] if isinstance(s['beat_close'], str) else format(s['beat_close'], '.0%')} |")
    L += ["", "AH fair-line accuracy vs market closing AH line (AHCh), test", "| model | n | MAE goals | mean bias (model-market) | exact | within 0.25 | gap>=0.5 | MAE vs opening line | market open->close MAE | close moved toward model | flagged gaps: back model side at close, ROI (n) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in r["ah_line_accuracy"].items():
        fl = a["flagged_gap_back_model_side_at_close"]
        L.append(f"| {k} | {a['n']} | {f(a['mae_vs_close'], d=3)} | {f(a['bias_vs_close'], d=3)} | {a['exact_vs_close']:.0%} | {a['within_quarter']:.0%} | {a['gap_ge_half']:.0%} | {a['mae_vs_open'][0]:.3f} | {a['market_open_vs_close_mae'][0]:.3f} | {float(a['market_moved_toward_model']):.0%} | {f(fl['roi'], True)} ({fl['n']}) |")
L += ["", "## One global setting or per-league?", f"Pooled-tuning best (SP1+I1+F1+E0): `{G['global_best']}`",
      "| league | own best | rank of global in league tuning | test LL own | test LL global | own - global (CI) | global - DS:v0.1 (CI) |", "|---|---|---|---|---|---|---|"]
for c, g in G["per_league"].items():
    L.append(f"| {leagues.LEAGUES[c]} | `{g['own_best']}` | {g['rank_of_global_in_league_tuning']} | {g['own_test_ll']:.4f} | {g['global_test_ll']:.4f} | {f(g['own_minus_global'])} | {f(g['global_minus_dsv01'])} |")
open(os.path.join(ROOT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
