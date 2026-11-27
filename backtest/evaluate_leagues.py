"""
evaluate_leagues.py - score the La Liga / Serie A / Ligue 1 walk-forward grids exactly as
evaluate.py does for the PL, plus AH fair-line accuracy and a global-vs-per-league check.

Per league:
  TUNING slice : 2022-23, 2023-24, 2024-25  -> choose config (1X2 log loss, pure model) and blend weight
  TEST slice   : 2025-26 + 2026-27 to date  -> scored once, never used for any choice
Market         : margin-free average odds (open = Avg*, close = AvgC*); Betfair Exchange (BFE*) where present.
Odds with overround outside 0.97-1.15 are skipped and listed (same rule as the PL).
AH line accuracy: model fair line (quarter line nearest an even home expected return at 2.00,
  ties -> nearer 0) vs the market closing AH line AHCh (and opening AHh), MAE in goals and mean
  bias (model - market; + = model rates the home side weaker than the market).
Global check: the single config with the best pooled tuning log loss over SP1+I1+F1+E0 vs each
  league's own best, compared on each test slice (paired bootstrap).
Output: results/leagues/<CODE>/{results.json,grid_tuning.csv,bets/,odds_anomalies_skipped.csv,ah_lines_test.csv}
        results/leagues/global.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import glob, json, sys
import numpy as np, pandas as pd
import dcwf, leagues
import evaluate as E

ROOT = os.path.join(dcwf.HERE, "results", "leagues")
TUNE, TEST, BASE_CFG, THR = E.TUNE, E.TEST, E.BASE_CFG, E.PRIMARY_THR
CODES = ["SP1", "I1", "F1"]
J = lambda o: o.item() if isinstance(o, np.generic) else (None if o is None else str(o))


def pred_dir(code):
    return os.path.join(dcwf.HERE, "results", "preds") if code == "E0" else os.path.join(ROOT, code, "preds")


def load_cache(code):
    df = dcwf.load_all() if code == "E0" else leagues.load_league(code)
    files = sorted(glob.glob(os.path.join(pred_dir(code), "*_a0.5.csv")))
    cache, n_drop = {}, None
    for f in files:
        d0 = E.build(df, f); d = E.add_market(d0)
        n_drop = len(d0) - len(d)
        cache[os.path.basename(f)[:-4]] = d
    return df, cache, n_drop


def tuning_grid(cache):
    rows = []
    for name, d in cache.items():
        tu = d[d.season.isin(TUNE)]
        rows.append(dict(config=name, **E.prob_metrics(tu, tu[["mH", "mD", "mA"]].values, tu.mO.values)))
    return pd.DataFrame(rows).sort_values("ll").reset_index(drop=True)


def ah_line_table(d):
    rows = []
    for (_, r), M in zip(d.iterrows(), d["_M"].values):
        rows.append((r.mid, r.season, leagues.fair_line(M), r.AHh, r.AHCh, r.FTHG - r.FTAG))
    return pd.DataFrame(rows, columns=["mid", "season", "model_line", "open_line", "close_line", "margin"])


def ah_accuracy(T, d):
    """T from ah_line_table on test slice; d the matching frame (for closing AH prices)."""
    t = T[T.close_line.notna()].copy()
    err = t.model_line - t.close_line
    o = dict(n=len(t), mae_vs_close=E.boot_mean(err.abs()), bias_vs_close=E.boot_mean(err),
             exact_vs_close=float((err == 0).mean()), within_quarter=float((err.abs() <= 0.25).mean()),
             gap_ge_half=float((err.abs() >= 0.5).mean()))
    to = t[t.open_line.notna()]
    o["mae_vs_open"] = E.boot_mean((to.model_line - to.open_line).abs())
    o["market_open_vs_close_mae"] = E.boot_mean((to.open_line - to.close_line).abs())
    o["market_moved_toward_model"] = float(((to.close_line - to.open_line) * (to.model_line - to.open_line) > 0)[to.model_line != to.open_line].mean()) if (to.model_line != to.open_line).any() else np.nan
    # flagged gaps (|model - close| >= 0.5): back the side the model prefers at the closing AH line / avg closing prices
    D = d.set_index("mid"); pnl = []
    for r in t[err.abs() >= 0.5].itertuples():
        x = D.loc[r.mid]; oh, oa = x.AvgCAHH, x.AvgCAHA
        if not E.ok_book([oh, oa]): continue
        if r.model_line > r.close_line:   # model thinks home is weaker -> back away at -close_line
            pnl.append(dcwf.ah_settle(-r.margin, -r.close_line, oa))
        else:
            pnl.append(dcwf.ah_settle(r.margin, r.close_line, oh))
    o["flagged_gap_back_model_side_at_close"] = dict(n=len(pnl), roi=E.boot_mean(pnl))
    return o


def evaluate_league(code, cache, ndrop=None):
    E.ANOMALIES.clear()
    out_dir = ROOT if code == "E0" else os.path.join(ROOT, code)
    os.makedirs(os.path.join(out_dir, "bets") if code != "E0" else out_dir, exist_ok=True)
    G = tuning_grid(cache)
    best = G.iloc[0].config
    tu = cache[best][cache[best].season.isin(TUNE)]
    BL = pd.DataFrame([dict(w=w, **E.prob_metrics(tu, *E.blend(tu, w, "o"))) for w in E.BLENDS])
    w_best = float(BL.sort_values("ll").iloc[0].w)
    base, cand = cache[BASE_CFG], cache[best]
    bt, ct = base[base.season.isin(TEST)], cand[cand.season.isin(TEST)]
    assert (bt.mid.values == ct.mid.values).all()
    y, yO = bt.y.values, bt.yO.values
    tab = {}
    def entry(lbl, P, pO):
        tab[lbl] = dict(ll=E.boot_mean(E.ll3(P, y)), brier=E.boot_mean(E.br3(P, y)), brier_ou=E.boot_mean(E.br2(pO, yO)),
                        slope_home=E.calib_slope(P[:, 0], (y == 0).astype(float)),
                        slope_pooled=E.calib_slope(P.ravel(), np.eye(3)[y].ravel()))
    Pb, pOb = E.blend(bt, 1.0); entry("DS:v0.1 settings (pure model)", Pb, pOb)
    Pc, pOc = E.blend(ct, 1.0); entry("best settings (pure model)", Pc, pOc)
    Pw, pOw = E.blend(ct, w_best, "o"); entry(f"best settings, blend w={w_best} with opening market", Pw, pOw)
    Po, pOo = E.blend(bt, 0.0, "o"); entry("market: opening avg, margin-free", Po, pOo)
    Pk, pOk = E.blend(bt, 0.0, "c"); entry("market: closing avg, margin-free", Pk, pOk)
    pdf = lambda A, B, f=E.ll3: E.boot_mean(f(A, y) - f(B, y))
    diffs = {"best - DS:v0.1 (LL)": pdf(Pc, Pb), "DS:v0.1 - closing (LL)": pdf(Pb, Pk), "best - closing (LL)": pdf(Pc, Pk),
             "best - opening (LL)": pdf(Pc, Po), "best - closing (Brier)": pdf(Pc, Pk, E.br3), "DS:v0.1 - closing (Brier)": pdf(Pb, Pk, E.br3),
             "best - closing (O/U Brier)": E.boot_mean(E.br2(pOc, yO) - E.br2(pOk, yO))}
    close_blend = {str(w): E.boot_mean(E.ll3(w * ct[["mH", "mD", "mA"]].values + (1 - w) * Pk, y) - E.ll3(Pk, y)) for w in [0.1, 0.25, 0.5]}
    # betting (flat GBP10, EV > 5%, one bet per match per market)
    betres = {}
    strategies = [("DS:v0.1 pure", bt, 1.0), ("best pure", ct, 1.0), ("best w=0.25", ct, 0.25)]
    if w_best not in (0.0, 0.25, 1.0): strategies.append((f"best w={w_best}", ct, w_best))
    for lbl, d, w in strategies:
        for venue in ["avg_open", "bf_open", "avg_close"]:
            b = E.bets(d, w, venue, THR)
            if code != "E0": b.to_csv(os.path.join(out_dir, "bets", f"{lbl.replace(':', '').replace(' ', '_').replace('=', '')}_{venue}_thr{THR}.csv"), index=False)
            s = E.bet_summary(b); s["by_market"] = {mk: E.bet_summary(g) for mk, g in b.groupby("market")} if len(b) else {}
            betres[f"{lbl} | {venue}"] = s
    # AH line accuracy (test)
    ahl = {}
    for lbl, d in [("DS:v0.1", bt), ("best", ct)]:
        T = ah_line_table(d); ahl[lbl] = ah_accuracy(T, d)
        if code != "E0": T.to_csv(os.path.join(out_dir, f"ah_lines_test_{lbl.replace(':', '')}.csv"), index=False)
    # home advantage: fitted h (DS:v0.1) vs long-run h0 (hafixed) - mean over tuning-slice fits
    def mean_h(cfg, sl):
        P = pd.read_csv(os.path.join(pred_dir(code), cfg + ".csv")); P = P[~P.mid.str.startswith("TONIGHT")]
        P = P[P.mid.str[:4].isin(sl)]; return float(np.exp(P.h).mean())
    ha = dict(fitted_dsv01_tune=mean_h(BASE_CFG, TUNE), longrun_h0_tune=mean_h("hl180_hafixed_rhofitted_lam3.0_a0.5", TUNE),
              fitted_dsv01_test=mean_h(BASE_CFG, TEST), longrun_h0_test=mean_h("hl180_hafixed_rhofitted_lam3.0_a0.5", TEST),
              actual_home_goal_ratio_test=float(bt.FTHG.sum() / bt.FTAG.sum()))
    A = pd.DataFrame(E.ANOMALIES, columns=["mid", "where", "odds", "overround"]).drop_duplicates(["mid", "where"])
    res = dict(league=leagues.LEAGUES[code], code=code, tune_n=len(tu), test_n=len(bt), best_config=best, blend_w=w_best,
               tuning_baseline=G[G.config == BASE_CFG].iloc[0].to_dict(), tuning_best=G.iloc[0].to_dict(), tuning_blend=BL.to_dict("records"),
               test_table=tab, paired_diffs=diffs, model_adds_to_closing=close_blend, betting_test=betres, ah_line_accuracy=ahl,
               home_advantage=ha, n_odds_anomalies=len(A), n_dropped_bad_or_missing_1x2=ndrop)
    if code != "E0":
        G.to_csv(os.path.join(out_dir, "grid_tuning.csv"), index=False)
        A.to_csv(os.path.join(out_dir, "odds_anomalies_skipped.csv"), index=False)
        json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=1, default=J)
    return res, G


if __name__ == "__main__":
    codes = CODES + ["E0"]
    allres, grids, caches = {}, {}, {}
    for code in codes:
        df, cache, ndrop = load_cache(code)
        res, G = evaluate_league(code, cache, ndrop)
        allres[code], grids[code], caches[code] = res, G, cache
        print(code, res["best_config"], res["blend_w"], {k: round(v["ll"][0], 4) for k, v in res["test_table"].items()}, flush=True)
    # ---- global vs per-league ----
    pooled = None
    for code in codes:
        g = grids[code][["config", "n", "ll"]].copy(); g["tot"] = g.ll * g.n
        pooled = g[["config", "tot", "n"]] if pooled is None else pooled.merge(g[["config", "tot", "n"]], on="config", suffixes=("", "_" + code))
    tcols = [c for c in pooled.columns if c.startswith("tot")]; ncols = [c for c in pooled.columns if c.startswith("n")]
    pooled["pooled_ll"] = pooled[tcols].sum(1) / pooled[ncols].sum(1)
    pooled = pooled.sort_values("pooled_ll"); gbest = pooled.iloc[0].config
    glob_rows = {}
    for code in codes:
        own = allres[code]["best_config"]
        dg, do, db = [caches[code][c] for c in (gbest, own, BASE_CFG)]
        dg, do, db = [x[x.season.isin(TEST)] for x in (dg, do, db)]
        y = dg.y.values; P = lambda x: x[["mH", "mD", "mA"]].values
        glob_rows[code] = dict(own_best=own, own_test_ll=float(E.ll3(P(do), y).mean()), global_test_ll=float(E.ll3(P(dg), y).mean()),
                               own_minus_global=E.boot_mean(E.ll3(P(do), y) - E.ll3(P(dg), y)),
                               global_minus_dsv01=E.boot_mean(E.ll3(P(dg), y) - E.ll3(P(db), y)),
                               tune_ll_own=float(grids[code].iloc[0].ll), tune_ll_global=float(grids[code].set_index("config").loc[gbest, "ll"]),
                               rank_of_global_in_league_tuning=int(grids[code].reset_index(drop=True).index[grids[code].config == gbest][0]) + 1)
    out = dict(global_best=gbest, pooled_top10=pooled.head(10)[["config", "pooled_ll"]].to_dict("records"), per_league=glob_rows,
               E0_reference=allres["E0"])
    json.dump(out, open(os.path.join(ROOT, "global.json"), "w"), indent=1, default=J)
    print(json.dumps(glob_rows, indent=1, default=J))
