"""
evaluate.py - score the walk-forward grid on holdout data, choose a config on the TUNING
slice only, then evaluate baseline vs chosen config once on the untouched TEST slice.

TUNING slice: 2022-23, 2023-24, 2024-25 (1,140 matches)
TEST slice  : 2025-26 + 2026-27 to 23 Nov 2026 (490 matches) - never used for any choice.
Market      : margin-free (proportional) average-bookmaker odds; 'open' = Avg* (collected
              Fri/Tue before the match), 'close' = AvgC*. Pinnacle close (PSC*) as secondary (<=2025-26).
Betting     : flat GBP10 per bet, max one bet per match per market (the highest-EV side), EV>thr.
"""
import os, json, glob, sys
import numpy as np, pandas as pd
import dcwf

HERE = dcwf.HERE; RES = os.path.join(HERE, "results")
TUNE = ["2223", "2324", "2425"]; TEST = ["2526", "2627"]
BASE_CFG = "hl92_hafitted_rhofitted_lam1.0_a0.5"   # = DS-v0.1 / dc-xgblend-1.0.0 settings
BLENDS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRS = [0.0, 0.03, 0.05, 0.10]
PRIMARY_THR = 0.05
STAKE = 10.0
RNG = np.random.default_rng(20261127); NB = 2000


OR_LO, OR_HI = 0.97, 1.15   # plausible overround range; outside = data error in source CSV, price skipped
ANOMALIES = []

def ok_book(odds, tag=None, mid=None):
    o = np.asarray(odds, float)
    if np.isnan(o).any() or (o <= 1).any(): return False
    r = (1 / o).sum(); good = OR_LO <= r <= OR_HI
    if not good and tag: ANOMALIES.append((mid, tag, [float(x) for x in o], float(r)))
    return good


def novig(df, cols):
    o = df[cols].values.astype(float); ip = 1 / o
    return ip / ip.sum(1, keepdims=True)


def model_probs(P):
    """P: frame with lh, la, rho -> arrays for 1X2, over2.5, and matrices list."""
    out = np.zeros((len(P), 4)); Ms = []
    g = np.arange(dcwf.MAX_GOALS + 1); tot = g[:, None] + g[None, :]
    for k, (lh, la, r) in enumerate(P[["lh", "la", "rho"]].values):
        M = dcwf.score_matrix(lh, la, r); Ms.append(M)
        out[k] = [np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum(), M[tot > 2.5].sum()]
    return out, Ms


def ll3(P, y):  # y in 0,1,2
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))

def br3(P, y):
    Y = np.eye(3)[y]; return ((P - Y) ** 2).sum(1)

def br2(p, y): return (p - y) ** 2

def ll2(p, y): return -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1))


def boot_mean(x, nb=NB):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    idx = RNG.integers(0, len(x), (nb, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def build(df, cfg_file):
    P = pd.read_csv(cfg_file)
    P = P[~P.mid.str.startswith("TONIGHT")]
    d = df.merge(P, on="mid", how="inner")
    pr, Ms = model_probs(d)
    d["mH"], d["mD"], d["mA"], d["mO"] = pr.T
    d["y"] = d.FTR.map({"H": 0, "D": 1, "A": 2}).values
    d["yO"] = ((d.FTHG + d.FTAG) > 2.5).astype(int)
    d["_M"] = Ms
    return d


def add_market(d):
    ok_o = d[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1); ok_c = d[["AvgCH", "AvgCD", "AvgCA"]].notna().all(axis=1)
    ovr = lambda c: (1 / d[c]).sum(axis=1)
    good = ovr(["AvgH", "AvgD", "AvgA"]).between(OR_LO, OR_HI) & ovr(["AvgCH", "AvgCD", "AvgCA"]).between(OR_LO, OR_HI)
    d = d[ok_o & ok_c & good].copy()
    d[["oH", "oD", "oA"]] = novig(d, ["AvgH", "AvgD", "AvgA"])
    d[["cH", "cD", "cA"]] = novig(d, ["AvgCH", "AvgCD", "AvgCA"])
    d["oO"] = novig(d, ["Avg>2.5", "Avg<2.5"])[:, 0]; d["cO"] = novig(d, ["AvgC>2.5", "AvgC<2.5"])[:, 0]
    ps = d[["PSCH", "PSCD", "PSCA"]].notna().all(axis=1)
    d[["pH", "pD", "pA"]] = np.nan
    d.loc[ps, ["pH", "pD", "pA"]] = novig(d[ps], ["PSCH", "PSCD", "PSCA"])
    return d


def blend(d, w, mkt="o"):
    P = w * d[["mH", "mD", "mA"]].values + (1 - w) * d[[mkt + "H", mkt + "D", mkt + "A"]].values
    pO = w * d.mO.values + (1 - w) * d[mkt + "O"].values
    return P, pO


def prob_metrics(d, P, pO):
    y, yO = d.y.values, d.yO.values
    return dict(n=len(d), ll=ll3(P, y).mean(), brier=br3(P, y).mean(), brier_ou=br2(pO, yO).mean(), ll_ou=ll2(pO, yO).mean())


def bets(d, w, venue="avg_open", thr=PRIMARY_THR, markets=("1X2", "OU", "AH")):
    """Return a DataFrame of simulated bets. venue: avg_open | bf_open | avg_close."""
    mk = "c" if venue == "avg_close" else "o"
    P, pO = blend(d, w, mk)
    com = 0.05 if venue.startswith("bf") else 0.0
    cols = {"avg_open": (["AvgH", "AvgD", "AvgA"], ["Avg>2.5", "Avg<2.5"], "AHh", ["AvgAHH", "AvgAHA"]),
            "bf_open": (["BFEH", "BFED", "BFEA"], ["BFE>2.5", "BFE<2.5"], "AHh", ["BFEAHH", "BFEAHA"]),
            "avg_close": (["AvgCH", "AvgCD", "AvgCA"], ["AvgC>2.5", "AvgC<2.5"], "AHCh", ["AvgCAHH", "AvgCAHA"])}[venue]
    close = {"avg_open": (["AvgCH", "AvgCD", "AvgCA"], ["AvgC>2.5", "AvgC<2.5"], ["AvgCAHH", "AvgCAHA"]),
             "bf_open": (["BFECH", "BFECD", "BFECA"], ["BFEC>2.5", "BFEC<2.5"], ["BFECAHH", "BFECAHA"]),
             "avg_close": (["AvgCH", "AvgCD", "AvgCA"], ["AvgC>2.5", "AvgC<2.5"], ["AvgCAHH", "AvgCAHA"])}[venue]
    eff = lambda o: 1 + (o - 1) * (1 - com)
    out = []
    D = d.reset_index(drop=True)
    O3 = D[cols[0]].values.astype(float); C3 = D[close[0]].values.astype(float)
    O2 = D[cols[1]].values.astype(float); C2 = D[close[1]].values.astype(float)
    cfair3 = D[["cH", "cD", "cA"]].values; cfairO = D.cO.values
    for i in range(len(D)):
        r = D.iloc[i]
        if not ok_book(C3[i], venue + ":1X2close", r.mid): C3[i] = np.nan
        if not ok_book(C2[i], venue + ":OUclose", r.mid): C2[i] = np.nan
        if "1X2" in markets and ok_book(O3[i], venue + ":1X2", r.mid):
            ev = P[i] * eff(O3[i]) - 1; k = int(np.argmax(ev))
            if ev[k] > thr:
                won = r.y == k
                pnl = STAKE * ((eff(O3[i][k]) - 1) if won else -1)
                out.append(("1X2", "HDA"[k], None, O3[i][k], ev[k], pnl, O3[i][k] / C3[i][k] - 1 if not np.isnan(C3[i][k]) else np.nan,
                            cfair3[i][k] * O3[i][k] - 1, r.mid, r.season))
        if "OU" in markets and ok_book(O2[i], venue + ":OU", r.mid):
            pp = np.array([pO[i], 1 - pO[i]]); ev = pp * eff(O2[i]) - 1; k = int(np.argmax(ev))
            if ev[k] > thr:
                won = (r.yO == 1) if k == 0 else (r.yO == 0)
                pnl = STAKE * ((eff(O2[i][k]) - 1) if won else -1)
                cf = cfairO[i] if k == 0 else 1 - cfairO[i]
                out.append(("OU2.5", ["O", "U"][k], 2.5, O2[i][k], ev[k], pnl, O2[i][k] / C2[i][k] - 1 if not np.isnan(C2[i][k]) else np.nan,
                            cf * O2[i][k] - 1, r.mid, r.season))
        if "AH" in markets:
            L = r[cols[2]]; oh, oa = r[cols[3][0]], r[cols[3][1]]
            if not np.isnan(L) and ok_book([oh, oa], venue + ":AH", r.mid) and w > 0:
                # AH uses the pure model score matrix (no market AH probs to blend with); EV is shrunk by w
                # towards zero-edge market: ev_blend = w*ev_model + (1-w)*ev_fair, ev_fair from no-vig AH prices
                M = r["_M"]
                evm = np.array([dcwf.ah_ev(M, L, oh, "H", com), dcwf.ah_ev(M, L, oa, "A", com)])
                ip = np.array([1 / oh, 1 / oa]); fair = ip / ip.sum()
                evf = np.array([fair[0] * eff(oh) - 1 + 0, fair[1] * eff(oa) - 1])  # approx (ignores push mass)
                ev = w * evm + (1 - w) * evf; k = int(np.argmax(ev))
                if ev[k] > thr:
                    margin = (r.FTHG - r.FTAG) if k == 0 else (r.FTAG - r.FTHG)
                    line = L if k == 0 else -L; o = [oh, oa][k]
                    pnl = STAKE * dcwf.ah_settle(margin, line, o, com)
                    ch = close[2]; same_line = (venue == "avg_close") or (r.AHCh == L)
                    co = r[ch[k]] if (same_line and ok_book([r[ch[0]], r[ch[1]]], venue + ":AHclose", r.mid)) else np.nan
                    out.append(("AH", ["H", "A"][k], line, o, ev[k], pnl, o / co - 1 if not np.isnan(co) else np.nan, np.nan, r.mid, r.season))
    return pd.DataFrame(out, columns=["market", "sel", "line", "odds", "ev", "pnl", "clv", "ev_vs_fair_close", "mid", "season"])


def bet_summary(b):
    if len(b) == 0: return dict(n=0)
    roi = boot_mean(b.pnl / STAKE); clv = boot_mean(b.clv)
    return dict(n=len(b), staked=len(b) * STAKE, pnl=float(b.pnl.sum()), roi=roi, clv=clv,
                beat_close=float((b.clv.dropna() > 0).mean()) if b.clv.notna().any() else np.nan)


def calib(p, y, bins=10):
    e = np.linspace(0, 1, bins + 1); rows = []
    for a, b_ in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b_)
        if m.sum(): rows.append((f"{a:.1f}-{b_:.1f}", int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return rows


def calib_slope(p, y):
    """Logistic recalibration slope b in logit(P(y))=a+b*logit(p). b<1 => overconfident."""
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.c_[np.ones_like(x), x]; beta = np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ beta)); W = mu * (1 - mu)
        beta += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(2), X.T @ (y - mu))
    return float(beta[1])


def fmt(t, pct=False, d=4):
    m, lo, hi = t
    if np.isnan(m): return "-"
    return f"{m*100:+.1f}% [{lo*100:+.1f}, {hi*100:+.1f}]" if pct else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


if __name__ == "__main__":
    os.makedirs(os.path.join(RES, "bets"), exist_ok=True)
    df = dcwf.load_all()
    files = sorted(glob.glob(os.path.join(RES, "preds", "*_a0.5.csv")))
    # ---------- 1. grid on TUNING slice (pure model, no market input) ----------
    grid = []; cache = {}
    for f in files:
        name = os.path.basename(f)[:-4]
        d = add_market(build(df, f)); cache[name] = d
        tu = d[d.season.isin(TUNE)]
        m = prob_metrics(tu, tu[["mH", "mD", "mA"]].values, tu.mO.values)
        grid.append(dict(config=name, **m))
    G = pd.DataFrame(grid).sort_values("ll"); G.to_csv(os.path.join(RES, "grid_tuning.csv"), index=False)
    best = G.iloc[0].config
    print(G.head(15).to_string()); print("BASELINE row:\n", G[G.config == BASE_CFG].to_string()); print("best:", best)
    # ---------- 2. blend weight chosen on TUNING slice (with opening market, i.e. info available at bet time) ----------
    tu = cache[best][cache[best].season.isin(TUNE)]
    bl = []
    for w in BLENDS:
        P, pO = blend(tu, w, "o"); m = prob_metrics(tu, P, pO); bl.append(dict(w=w, **m))
    BL = pd.DataFrame(bl); print(BL.to_string())
    w_best = float(BL.sort_values("ll").iloc[0].w)
    # ROI on tuning slice across blends/thresholds (diagnostic, avg opening)
    roi_tune = []
    for w in BLENDS[1:]:
        for thr in THRS:
            b = bets(tu, w, "avg_open", thr); s = bet_summary(b)
            roi_tune.append(dict(w=w, thr=thr, n=s["n"], roi=s.get("roi", (np.nan,))[0], clv=s.get("clv", (np.nan,))[0]))
    pd.DataFrame(roi_tune).to_csv(os.path.join(RES, "tuning_roi_by_blend_thr.csv"), index=False)
    json.dump(dict(best_config=best, blend_w=w_best, tune=TUNE, test=TEST), open(os.path.join(RES, "selection.json"), "w"), indent=1)
    print("chosen blend w =", w_best)
    # ---------- 3. TEST slice: baseline vs chosen ----------
    base = cache[BASE_CFG]; cand = cache[best]
    bt, ct = base[base.season.isin(TEST)], cand[cand.season.isin(TEST)]
    assert (bt.mid.values == ct.mid.values).all()
    y, yO = bt.y.values, bt.yO.values
    rows = {}
    def entry(label, P, pO, d_bets=None):
        rows[label] = dict(ll=boot_mean(ll3(P, y)), brier=boot_mean(br3(P, y)), brier_ou=boot_mean(br2(pO, yO)),
                           slope_home=calib_slope(P[:, 0], (y == 0).astype(float)))
    Pb, pOb = blend(bt, 1.0); entry("DS:v0.1 baseline (pure model)", Pb, pOb)
    Pc, pOc = blend(ct, 1.0); entry(f"best config pure ({best})", Pc, pOc)
    Pcw, pOcw = blend(ct, w_best, "o"); entry(f"best config + {int(w_best*100)}% model/{int((1-w_best)*100)}% opening market", Pcw, pOcw)
    Pbw, pObw = blend(bt, 0.5, "o"); entry("DS:v0.1 50/50 with opening market", Pbw, pObw)
    Pc25, pOc25 = blend(ct, 0.25, "o"); entry("best config 25% model/75% opening market", Pc25, pOc25)
    Po, pOo = blend(bt, 0.0, "o"); entry("market: opening avg, margin-free", Po, pOo)
    Pk, pOk = blend(bt, 0.0, "c"); entry("market: closing avg, margin-free", Pk, pOk)
    # paired differences (negative = first better)
    def pdiff(Pa, Pb_, f=ll3): return boot_mean(f(Pa, y) - f(Pb_, y))
    diffs = {
        "best_pure - baseline (logloss)": pdiff(Pc, Pb), "best_pure - baseline (brier)": pdiff(Pc, Pb, br3),
        "best_blend - baseline (logloss)": pdiff(Pcw, Pb), "best_blend - baseline (brier)": pdiff(Pcw, Pb, br3),
        "baseline - closing mkt (logloss)": pdiff(Pb, Pk), "best_pure - closing mkt (logloss)": pdiff(Pc, Pk),
        "best_blend - closing mkt (logloss)": pdiff(Pcw, Pk), "baseline - opening mkt (logloss)": pdiff(Pb, Po),
        "best_pure - opening mkt (logloss)": pdiff(Pc, Po),
        "best_w25 - opening mkt (logloss)": pdiff(Pc25, Po), "best_w25 - baseline (logloss)": pdiff(Pc25, Pb),
        "best_pure - baseline (OU brier)": boot_mean(br2(pOc, yO) - br2(pOb, yO)),
        "best_blend - opening mkt (logloss)": pdiff(Pcw, Po),
        "baseline - closing mkt (OU brier)": boot_mean(br2(pOb, yO) - br2(pOk, yO)),
        "best_pure - closing mkt (OU brier)": boot_mean(br2(pOc, yO) - br2(pOk, yO)),
    }
    # does the model add info to the CLOSING market? (blend with close, on test)
    close_blend = {w: boot_mean(ll3(w * ct[["mH", "mD", "mA"]].values + (1 - w) * Pk, y) - ll3(Pk, y)) for w in [0.1, 0.25, 0.5]}
    # Pinnacle close subset (2025-26)
    ps = bt.pH.notna().values
    pin = dict(n=int(ps.sum()), baseline_minus_pinnacle=boot_mean(ll3(Pb[ps], y[ps]) - ll3(bt.loc[ps, ["pH", "pD", "pA"]].values, y[ps])),
               best_minus_pinnacle=boot_mean(ll3(Pc[ps], y[ps]) - ll3(bt.loc[ps, ["pH", "pD", "pA"]].values, y[ps])))
    # betting on TEST
    betres = {}
    for label, d, w in [("DS:v0.1 baseline (w=1)", bt, 1.0), ("best pure (w=1)", ct, 1.0), ("best blend (w=0.25)", ct, 0.25), ("DS:v0.1 50/50 blend", bt, 0.5)]:
        for venue in ["avg_open", "bf_open", "avg_close"]:
            for thr in THRS:
                b = bets(d, w, venue, thr)
                b.to_csv(os.path.join(RES, "bets", f"{label.split(' ')[0].replace(':','')}_{label.split(' ')[1].replace('/','-')}_{'w'+str(w)}_{venue}_thr{thr}.csv"), index=False) if thr == PRIMARY_THR else None
                s = bet_summary(b); s["by_market"] = {mk: bet_summary(g) for mk, g in b.groupby("market")} if len(b) else {}
                betres[f"{label} | {venue} | EV>{thr:.0%}"] = s
    # calibration
    cal = {"baseline": calib(np.r_[Pb[:, 0], Pb[:, 1], Pb[:, 2]], np.r_[y == 0, y == 1, y == 2].astype(float)),
           "best_pure": calib(np.r_[Pc[:, 0], Pc[:, 1], Pc[:, 2]], np.r_[y == 0, y == 1, y == 2].astype(float)),
           "closing_market": calib(np.r_[Pk[:, 0], Pk[:, 1], Pk[:, 2]], np.r_[y == 0, y == 1, y == 2].astype(float))}
    # ---------- 4. tonight-style games (model home prob >> market) over the FULL holdout 2022-23..now ----------
    ts = {}
    allb = base.copy()
    for lbl, d in [("baseline", base), ("best", cand)]:
        for gap in [0.10, 0.13]:
            m = (d.mH - d.cH) >= gap
            s = d[m]
            if len(s) == 0: continue
            ev_home_open = s.mH * s.AvgH - 1
            pnl_open = np.where(s.y == 0, s.AvgH - 1, -1.0)
            bf = s.BFEH.notna()
            pnl_bf = np.where(s[bf].y == 0, (s[bf].BFEH - 1) * 0.95, -1.0)
            ts[f"{lbl} gap>={gap:.2f}"] = dict(n=int(m.sum()), mean_model_pH=float(s.mH.mean()), mean_open_mkt_pH=float(s.oH.mean()),
                mean_close_mkt_pH=float(s.cH.mean()), actual_home_win=float((s.y == 0).mean()),
                roi_back_home_avg_open=boot_mean(pnl_open), n_bf=int(bf.sum()), roi_back_home_bf_open=boot_mean(pnl_bf),
                clv_back_home=boot_mean(s.AvgH / s.AvgCH - 1),
                ll_model=float(ll3(s[["mH", "mD", "mA"]].values, s.y.values).mean()), ll_close=float(ll3(s[["cH", "cD", "cA"]].values, s.y.values).mean()))
    # mean |model-market| (overconfidence / disagreement)
    dis = {lbl: dict(mean_abs_gap_home=float((d.mH - d.cH).abs().mean()), sd_model_pH=float(d.mH.std()), sd_close_pH=float(d.cH.std()))
           for lbl, d in [("baseline", bt), ("best", ct)]}
    # alpha (xG weight) - 2026-27 only, exploratory
    alpha_rows = []
    for a in ["1.0", "0.5", "0.0"]:
        for cfgn in [BASE_CFG, best]:
            f = os.path.join(RES, "preds", cfgn[:-4] + "_a" + a + ".csv") if not cfgn.endswith("a" + a) else os.path.join(RES, "preds", cfgn + ".csv")
            f = os.path.join(RES, "preds", cfgn.rsplit("_a", 1)[0] + "_a" + a + ".csv")
            if not os.path.exists(f): continue
            d = add_market(build(df, f)); d = d[d.season == "2627"]
            d = d[d.Date >= "2026-09-01"]  # weeks with >=2 matchweeks of xG data
            alpha_rows.append(dict(config=cfgn.rsplit("_a", 1)[0], alpha=a, n=len(d), ll=boot_mean(ll3(d[["mH", "mD", "mA"]].values, d.y.values)),
                                   close_ll=float(ll3(d[["cH", "cD", "cA"]].values, d.y.values).mean())))
    # tonight: Forest v Chelsea under each config
    tonight = []
    for f in sorted(glob.glob(os.path.join(RES, "preds", "*.csv"))):
        t = pd.read_csv(f); t = t[t.mid.str.startswith("TONIGHT")]
        if len(t):
            M = dcwf.score_matrix(t.lh.iloc[0], t.la.iloc[0], t.rho.iloc[0])
            tonight.append(dict(config=os.path.basename(f)[:-4], pH=np.tril(M, -1).sum(), pD=np.trace(M), pA=np.triu(M, 1).sum()))
    A = pd.DataFrame(ANOMALIES, columns=["mid", "where", "odds", "overround"]).drop_duplicates(["mid", "where"])
    A.to_csv(os.path.join(RES, "odds_anomalies_skipped.csv"), index=False)
    TN = pd.DataFrame(tonight); TN.to_csv(os.path.join(RES, "tonight_NFO_CHE_by_config.csv"), index=False)
    out = dict(n_odds_anomalies=len(A), selection=dict(best_config=best, blend_w=w_best), tuning_blend=bl, test_n=len(bt),
               test_table=rows, paired_diffs=diffs, model_adds_to_closing=close_blend, pinnacle_2526=pin,
               betting_test=betres, calibration=cal, tonight_style=ts, disagreement=dis, alpha_2627=alpha_rows,
               tonight_best=TN[TN.config == best].to_dict("records"), tonight_base=TN[TN.config == BASE_CFG].to_dict("records"))
    json.dump(out, open(os.path.join(RES, "results.json"), "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print(json.dumps(out, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))[:20000])
