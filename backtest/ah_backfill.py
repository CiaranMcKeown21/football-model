"""ah_backfill.py - how good is the model at predicting the Asian-handicap LINE? (PL only, SANDBOX)

Walk-forward model fair AH lines (strictly out-of-sample: each match-week fitted only on earlier matches,
see dcwf.walk_forward; lambdas read from results/preds/<config>.csv) vs the market's AH line on the
490-match TEST slice (2025-26 + 2026-27 to 23 Nov 2026).

Market lines (football-data.co.uk, see data/notes.txt):
  AHCh = closing market handicap (home), AHh = pre-closing market handicap (Fri/Tue afternoon ~ 'morning').
  These are the consensus market lines (not Betfair-specific - football-data has no separate Betfair line);
  Betfair Exchange prices at those lines: BFECAHH/BFECAHA (closing), BFEAHH/BFEAHA (pre-closing).
Fair line = ahline.fair_line (quarter line where home commission-free EV at evens is closest to 0).
Writes results/ah_line_accuracy.md and results/ah_backfill_rows.csv. NEVER writes to football.db.
"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import dcwf, ahline

RES = os.path.join(HERE, "results")
TEST = ["2526", "2627"]
MODELS = {"DS:v0.1": "hl92_hafitted_rhofitted_lam1.0_a0.5", "DS:v0.2-wf": "hl180_hafixed_rhofitted_lam3.0_a0.5"}
COMM = 0.05
RNG = np.random.default_rng(20261127); NB = 2000


def ok_pair(h, a):
    if not (h > 1 and a > 1) or np.isnan(h) or np.isnan(a):
        return False
    return 0.97 <= 1 / h + 1 / a <= 1.15


def mf(h, a):
    return (1 / h) / (1 / h + 1 / a)


def boot(x, f=np.mean):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (f(x) if len(x) else np.nan, np.nan, np.nan)
    idx = RNG.integers(0, len(x), (NB, len(x))); s = np.array([f(x[i]) for i in idx])
    return float(f(x)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def flag_n(n):
    return "VERY SMALL (n<30)" if n < 30 else "SMALL (n<100)" if n < 100 else ""


def build(df, cfg):
    P = pd.read_csv(os.path.join(RES, "preds", f"{cfg}.csv")); P = P[~P.mid.str.startswith("TONIGHT")]
    d = df[df.season.isin(TEST)].merge(P, on="mid", how="inner")
    rows = []
    for r in d.itertuples(index=False):
        M = dcwf.score_matrix(r.lh, r.la, r.rho); dist = ahline.margin_dist(M)
        fl = ahline.fair_line(dist)
        rec = dict(mid=r.mid, season=r.season, date=str(r.Date.date()), home=r.HomeTeam, away=r.AwayTeam, hg=int(r.FTHG), ag=int(r.FTAG),
                   lh=r.lh, la=r.la, rho=r.rho, model_line=fl["line"], model_price=fl["home_price"], close_line=r.AHCh, pre_line=r.AHh)
        rec["gap_close"] = fl["line"] - r.AHCh if not np.isnan(r.AHCh) else np.nan
        rec["gap_pre"] = fl["line"] - r.AHh if not np.isnan(r.AHh) else np.nan
        # probability view at the closing line
        if not np.isnan(r.AHCh):
            rec["model_p_close"] = ahline.cover_prob(dist, r.AHCh)
            rec["bf_p_close"] = mf(r.BFECAHH, r.BFECAHA) if ok_pair(r.BFECAHH, r.BFECAHA) else np.nan
            rec["avg_p_close"] = mf(r.AvgCAHH, r.AvgCAHA) if ok_pair(r.AvgCAHH, r.AvgCAHA) else np.nan
            rec["out_close"] = ahline.ah_outcome(r.FTHG, r.FTAG, r.AHCh)
        if not np.isnan(r.AHh):
            rec["bf_pre_h"] = r.BFEAHH if ok_pair(r.BFEAHH, r.BFEAHA) else np.nan
            rec["bf_pre_a"] = r.BFEAHA if ok_pair(r.BFEAHH, r.BFEAHA) else np.nan
            rec["model_p_pre"] = ahline.cover_prob(dist, r.AHh)
        rows.append(rec)
    return pd.DataFrame(rows)


def seg_table(d, key_series, val):
    t = pd.DataFrame({"k": key_series, "v": val}).dropna()
    g = t.groupby("k").v.agg(["count", "mean", lambda s: s.abs().mean()]).reset_index()
    g.columns = ["segment", "n", "mean", "mae"]
    return g.sort_values("n", ascending=False)


def analyse(name, d):
    out = {}; L = [f"## {name}", ""]
    c = d.dropna(subset=["gap_close"])
    n = len(c); bias = boot(c.gap_close); mae = boot(c.gap_close.abs())
    exact = (c.gap_close == 0).mean(); within = (c.gap_close.abs() <= 0.25).mean()
    out.update(n=n, bias=bias, mae=mae, exact=exact, within_025=within)
    L += [f"**vs market CLOSING line (AHCh), n={n}:** MAE **{mae[0]:.3f} goals** [95% CI {mae[1]:.3f}, {mae[2]:.3f}], "
          f"mean bias **{bias[0]:+.3f}** [{bias[1]:+.3f}, {bias[2]:+.3f}] (negative = model rates the HOME side stronger than the market). "
          f"Same line {100*exact:.0f}%, within 0.25 {100*within:.0f}%.", ""]
    dist = c.gap_close.round(2).value_counts().sort_index()
    L += ["Gap distribution (model - closing line, goals):", "",
          "| gap | " + " | ".join(f"{k:+.2f}" for k in dist.index) + " |", "|---|" + "---|" * len(dist),
          "| n | " + " | ".join(str(v) for v in dist.values) + " |", ""]
    p = c.dropna(subset=["model_p_close", "bf_p_close"])
    pg = p.model_p_close - p.bf_p_close
    out["prob_gap_bf"] = dict(n=len(p), mean=float(pg.mean()), mean_abs=float(pg.abs().mean()))
    L += [f"Cover-probability gap at the closing line vs Betfair closing (margin-free), n={len(p)}: mean {100*pg.mean():+.1f}pp, "
          f"mean abs {100*pg.abs().mean():.1f}pp.", ""]
    # outcome scoring on half-goal closing lines (binary, no push): model vs Betfair closing
    h = p[(p.close_line * 2) % 2 == 1]
    y = h.out_close.map({"WIN": 1, "LOSS": 0}).astype(float)
    for lab, col in (("model", "model_p_close"), ("Betfair close", "bf_p_close")):
        pr = h[col].clip(1e-6, 1 - 1e-6)
        out[f"half_line_{lab}"] = dict(n=len(h), brier=float(((pr - y) ** 2).mean()), logloss=float(-(y * np.log(pr) + (1 - y) * np.log(1 - pr)).mean()))
    dl = -(y * np.log(h.model_p_close.clip(1e-6)) + (1 - y) * np.log((1 - h.model_p_close).clip(1e-6))) + \
         (y * np.log(h.bf_p_close.clip(1e-6)) + (1 - y) * np.log((1 - h.bf_p_close).clip(1e-6)))
    dci = boot(dl.values)
    L += [f"Predicting the result AT the closing line (half-goal lines only, binary, n={len(h)}): log loss model "
          f"{out['half_line_model']['logloss']:.4f} vs Betfair close {out['half_line_Betfair close']['logloss']:.4f} "
          f"(difference {dci[0]:+.4f} [{dci[1]:+.4f}, {dci[2]:+.4f}]; positive = market better). "
          f"Brier {out['half_line_model']['brier']:.4f} vs {out['half_line_Betfair close']['brier']:.4f}. {flag_n(len(h))}", ""]
    # bias breakdowns
    team = pd.concat([pd.DataFrame({"k": c.home, "v": c.gap_close}), pd.DataFrame({"k": c.away, "v": -c.gap_close})])
    tt = seg_table(None, team.k.values, team.v.values)
    tt["flag"] = tt.n.map(flag_n)
    out["team"] = tt.to_dict("records")
    fav = np.where(c.close_line < 0, "home fav (line<0)", np.where(c.close_line > 0, "home dog (line>0)", "level (line 0)"))
    big = np.where(c.close_line <= -1, "home fav by 1+ goals", np.where(c.close_line >= 1, "away fav by 1+ goals", "within +/-0.75"))
    bucket = pd.cut(c.gap_close, [-9, -0.51, -0.26, -0.01, 0.01, 0.26, 0.51, 9],
                    labels=["<=-0.75", "-0.5", "-0.25", "0", "+0.25", "+0.5", ">=+0.75"])
    def tbl(title, k, v=c.gap_close.values):
        s = seg_table(None, np.asarray(k), v); s["flag"] = s.n.map(flag_n)
        out[title] = s.to_dict("records")
        return ["", f"### Bias by {title}", "", "| segment | n | mean error | MAE | sample |", "|---|---|---|---|---|"] + \
               [f"| {r.segment} | {r.n} | {r.mean:+.3f} | {r.mae:.3f} | {r.flag} |" for r in s.itertuples()]
    L += tbl("home favourite vs underdog", fav) + tbl("favourite size", big) + tbl("season", c.season.values) + \
         tbl("gap bucket", bucket.astype(str).values)
    tt2 = tt[tt.n >= 20].copy(); tt2["abs"] = tt2["mean"].abs()
    L += ["", "### Bias by team (team perspective: negative = model rates the team stronger than the market; teams with n>=20, sorted by |bias|)", "",
          "| team | n | mean error | MAE | sample |", "|---|---|---|---|---|"] + \
         [f"| {r.segment} | {r.n} | {r.mean:+.3f} | {r.mae:.3f} | {r.flag} |" for r in tt2.sort_values("abs", ascending=False).itertuples()]
    # flagged games: |model - pre-closing line| >= 0.5, back model side at pre-closing Betfair price
    f = d.dropna(subset=["gap_pre"])
    f = f[f.gap_pre.abs() >= 0.5]
    res, move = [], {"toward": 0, "away": 0, "none": 0}
    for r in f.itertuples():
        side = "HOME" if r.gap_pre < 0 else "AWAY"
        o = ahline.ah_outcome(r.hg, r.ag, r.pre_line, side)
        px = r.bf_pre_h if side == "HOME" else r.bf_pre_a
        res.append((o, ahline.outcome_return(o, 2.0), ahline.outcome_return(o, px, COMM) if px == px else np.nan))
        if not np.isnan(r.close_line):
            mv = r.close_line - r.pre_line
            move["none" if mv == 0 else "toward" if (mv < 0) == (r.gap_pre < 0) else "away"] += 1
    oc = pd.Series([o for o, _, _ in res]).value_counts().to_dict()
    roi = boot([x for _, _, x in res])
    cover = np.mean([o in ("WIN", "HALF_WIN") for o, _, _ in res]) if res else np.nan
    out["flagged"] = dict(n=len(res), outcomes=oc, cover=cover, roi_bf_pre=roi, movement=move)
    L += ["", f"### Flagged games (|model line - pre-closing line| >= 0.5; back the model's side at the pre-closing line and Betfair price, 5% commission)", "",
          f"n={len(res)} {flag_n(len(res))}; outcomes {oc}; cover (win or half-win) {100*cover:.0f}%; "
          f"ROI {100*roi[0]:+.1f}% [95% CI {100*roi[1]:+.1f}, {100*roi[2]:+.1f}] (priced n={int(np.sum(~np.isnan([x for _,_,x in res])))}). "
          f"Line movement pre-close -> close: toward model {move['toward']}, away {move['away']}, unchanged {move['none']}.", ""]
    # all-games line movement relative to model view
    a = d.dropna(subset=["gap_pre", "close_line"]); a = a[a.gap_pre != 0]
    mv = a.close_line - a.pre_line
    tw = int(((mv != 0) & ((mv < 0) == (a.gap_pre < 0))).sum()); aw = int(((mv != 0) & ((mv < 0) != (a.gap_pre < 0))).sum())
    out["movement_all_disagreements"] = dict(n=len(a), toward=tw, away=aw, none=int((mv == 0).sum()))
    L += [f"All games where model and pre-closing line disagree (n={len(a)}): the line then moved toward the model {tw}, away {aw}, unchanged {int((mv == 0).sum())}.", ""]
    return out, L


def main():
    df = dcwf.load_all()
    all_rows = []; summary = {}
    L = ["# How good is the model at predicting the Asian-handicap line? (PL walk-forward backfill, SANDBOX)", "",
         f"Generated by `backtest/ah_backfill.py`. Test slice: {', '.join(TEST)} (to 23 Nov 2026), strictly out-of-sample "
         "(each match-week fitted only on earlier matches). Market line = football-data.co.uk consensus market handicap "
         "(AHCh closing, AHh pre-closing); football-data does not publish a separate Betfair line, but Betfair Exchange "
         "prices at those lines are used for the probability and ROI views. Fair line = quarter line where the home side's "
         "commission-free EV at evens is closest to zero. Data: backtest/data/raw (SHA256 in data/SOURCES.md). "
         "These rows are NOT in football.db.", ""]
    pre = df[df.season.isin(TEST)].dropna(subset=["AHh", "AHCh"])
    g = pre.AHh - pre.AHCh
    L += [f"**Reference - how far the market itself moves:** pre-closing line vs closing line, n={len(pre)}: MAE {g.abs().mean():.3f} goals, "
          f"mean {g.mean():+.3f}, unchanged {100*(g == 0).mean():.0f}%.", ""]
    summary["market_pre_vs_close"] = dict(n=len(pre), mae=float(g.abs().mean()), mean=float(g.mean()), same=float((g == 0).mean()))
    for name, cfg in MODELS.items():
        d = build(df, cfg); d["model"] = name; all_rows.append(d)
        s, l = analyse(f"{name} ({cfg})", d); summary[name] = s; L += l
    S = ["## Summary", ""]
    for name in MODELS:
        x = summary[name]; fav = {r["segment"]: r for r in x["home favourite vs underdog"]}
        big = {r["segment"]: r for r in x["favourite size"]}; f = x["flagged"]; mv = f["movement"]
        S.append(f"- **{name}**: MAE {x['mae'][0]:.3f} goals vs the closing line (same line {100*x['exact']:.0f}%, within 0.25 "
                 f"{100*x['within_025']:.0f}%), overall bias {x['bias'][0]:+.3f}. Home favourites {fav['home fav (line<0)']['mean']:+.3f} "
                 f"(n={fav['home fav (line<0)']['n']}), home underdogs {fav['home dog (line>0)']['mean']:+.3f} (n={fav['home dog (line>0)']['n']}), "
                 f"1+ goal home favourites {big['home fav by 1+ goals']['mean']:+.3f} (n={big['home fav by 1+ goals']['n']}). "
                 f"Flagged (|gap|>=0.5 pre-close) n={f['n']}: ROI {100*f['roi_bf_pre'][0]:+.1f}% "
                 f"[{100*f['roi_bf_pre'][1]:+.1f}, {100*f['roi_bf_pre'][2]:+.1f}], line moved toward model {mv['toward']} / away {mv['away']} / unchanged {mv['none']}.")
    S += ["- **Main bias (both models):** the model's lines are compressed toward 0 - it under-rates favourites and over-rates "
          "underdogs relative to the market (positive error when the home side is favourite, negative when it is the underdog, "
          "growing with favourite size). Overall bias is ~0 only because the two cancel. Candidate causes to test out-of-sample: "
          "ridge shrinkage too strong, goals/xG target compression, and Poisson tails. Do not change the model on this sample alone.",
          f"- For scale: the market's own pre-close -> close line move has MAE {summary['market_pre_vs_close']['mae']:.3f} goals.", ""]
    L[L.index("## " + list(MODELS)[0] + f" ({MODELS[list(MODELS)[0]]})"):0] = S
    pd.concat(all_rows).to_csv(os.path.join(RES, "ah_backfill_rows.csv"), index=False)
    open(os.path.join(RES, "ah_line_accuracy.md"), "w").write("\n".join(L) + "\n")
    json.dump(summary, open(os.path.join(RES, "ah_line_accuracy.json"), "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print("\n".join(L))


if __name__ == "__main__":
    main()
