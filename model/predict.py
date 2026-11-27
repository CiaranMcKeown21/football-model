"""predict.py - generate PL fixture probabilities with dc_model (Data Scientist agent).
Usage: FD_DIR=<dir with E0_*.csv + fixtures list csv> python3 predict.py <fixtures.csv> <ref_date YYYY-MM-DD> <out_dir> <xi> <lam> <alpha>
Fixture csv columns: date,kickoff_uk,home,away  (team names in football-data.co.uk spelling)
Bookmaker odds are NEVER read here."""
import sys, os, json, hashlib, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from dc_model import *
from backtest import allm, train_pool, priors_for, prev

fx_path, ref, out_dir, xi, lam, alpha = sys.argv[1], pd.Timestamp(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
season = '2627'
pri, (pa, pdn, nt) = priors_for(season)
m = DixonColes(xi, lam, alpha, pri).fit(train_pool, ref)
cur = allm[(allm.season == season) & (allm.Date < ref)]
hist = allm[allm.Date < ref]
promoted = set(pri)

def last6(t):
    g = hist[(hist.HomeTeam == t) | (hist.AwayTeam == t)].tail(6); s = []; pts = 0
    for _, r in g.iterrows():
        home = r.HomeTeam == t; gf, ga = (r.FTHG, r.FTAG) if home else (r.FTAG, r.FTHG)
        res = 'W' if gf > ga else 'D' if gf == ga else 'L'; pts += {'W': 3, 'D': 1, 'L': 0}[res]
        s.append(f"{res} {int(gf)}-{int(ga)} {'v' if home else '@'} {r.AwayTeam if home else r.HomeTeam}")
    return s, pts

def venue_stats(t, home):
    g = cur[cur.HomeTeam == t] if home else cur[cur.AwayTeam == t]
    gf = g.FTHG if home else g.FTAG; ga = g.FTAG if home else g.FTHG
    xf = g.HxG if home else g.AxG; xa = g.AxG if home else g.HxG
    return dict(n=len(g), gf_pg=round(gf.mean(), 2), ga_pg=round(ga.mean(), 2), xgf_pg=round(xf.mean(), 2), xga_pg=round(xa.mean(), 2))

def season_xg(t):
    h, a = cur[cur.HomeTeam == t], cur[cur.AwayTeam == t]; n = len(h) + len(a)
    return dict(n=n, gf=int(h.FTHG.sum() + a.FTAG.sum()), ga=int(h.FTAG.sum() + a.FTHG.sum()),
                xgf=round(h.HxG.sum() + a.AxG.sum(), 1), xga=round(h.AxG.sum() + a.HxG.sum(), 1))

def team_n(t):
    return int(((train_pool.Date < ref) & ((train_pool.HomeTeam == t) | (train_pool.AwayTeam == t))).sum())

fx = pd.read_csv(fx_path); rows = []; full = []
for _, f in fx.iterrows():
    H, A = f.home, f.away
    M, lh, la = m.score_matrix(H, A); mk = markets(M)
    h2h = hist[((hist.HomeTeam == H) & (hist.AwayTeam == A)) | ((hist.HomeTeam == A) & (hist.AwayTeam == H))]
    h2h_list = [f"{r.Date.date()} {r.HomeTeam} {int(r.FTHG)}-{int(r.FTAG)} {r.AwayTeam}" for _, r in h2h.iterrows()]
    nH, nA = team_n(H), team_n(A); nmin = min(nH, nA)
    sH, sA = season_xg(H), season_xg(A)
    reasons = []
    if H in promoted or A in promoted:
        p = [t for t in (H, A) if t in promoted]; reasons.append(f"promoted side(s) {', '.join(p)}: rating shrunk to promoted-team prior")
    if nmin < 20: conf = 'low'; reasons.append(f"only {nmin} PL matches since 2023-24 for one side")
    elif nmin < 40 or H in promoted or A in promoted: conf = 'med'; reasons.append(f"min {nmin} PL matches since 2023-24")
    else: conf = 'high'; reasons.append(f"both sides >=40 PL matches since 2023-24 ({nH}/{nA})")
    for t, s in ((H, sH), (A, sA)):
        if s['n'] and abs((s['gf'] - s['ga']) - (s['xgf'] - s['xga'])) / s['n'] > 0.6:
            reasons.append(f"{t} goal diff and xG diff diverge strongly this season ({s['gf']}-{s['ga']} vs xG {s['xgf']}-{s['xga']})")
    if conf == 'high' and len(reasons) > 1: conf = 'med'
    l6H, pH = last6(H); l6A, pA = last6(A)
    rec = dict(date=f.date, kickoff_uk=f.kickoff_uk, home=H, away=A,
               p_home=mk['p_home'], p_draw=mk['p_draw'], p_away=mk['p_away'], xg_home=float(lh), xg_away=float(la),
               **{k: mk[k] for k in mk if k.startswith(('p_over', 'p_under', 'p_btts'))},
               top_scores=mk['top_scores'], confidence=conf, confidence_reason='; '.join(reasons),
               n_train_matches=m.n_train, n_pl_matches_home_team=nH, n_pl_matches_away_team=nA,
               home_last6=l6H, home_last6_pts=pH, away_last6=l6A, away_last6_pts=pA,
               home_at_home_2627=venue_stats(H, True), away_away_2627=venue_stats(A, False),
               home_season_2627=sH, away_season_2627=sA, h2h_pl_since_2022=h2h_list,
               ratings=dict(home_att=m.att[H], home_def=m.dfn[H], away_att=m.att[A], away_def=m.dfn[A]))
    full.append(rec)
    rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not isinstance(v, (list, dict))} |
                dict(top5_scores='; '.join(f"{s} {p:.1%}" for s, p in mk['top_scores']),
                     home_last6=' | '.join(l6H), away_last6=' | '.join(l6A), h2h_n=len(h2h_list),
                     home_xg_for_ag_2627=f"{sH['xgf']}/{sH['xga']} ({sH['n']}g)", away_xg_for_ag_2627=f"{sA['xgf']}/{sA['xga']} ({sA['n']}g)"))
meta = dict(generated_at=dt.datetime.now(dt.timezone.utc).astimezone().isoformat(), model_version=MODEL_VERSION,
            fit_ref_date=str(ref.date()), hyperparams=dict(xi_per_day=xi, half_life_days=round(np.log(2) / xi, 1), ridge_lambda=lam, alpha_goals_weight=alpha),
            fitted=dict(mu=m.mu, home_adv=m.h, home_adv_multiplier=float(np.exp(m.h)), rho=m.rho, n_train=m.n_train, eff_n=m.eff_n, converged=m.converged),
            promoted_prior=dict(att=pa, dfn=pdn, n_teams=nt, teams=sorted(promoted)),
            team_ratings={t: dict(att=m.att[t], dfn=m.dfn[t]) for t in sorted(set(cur.HomeTeam))})
json.dump(dict(meta=meta, fixtures=full), open(os.path.join(out_dir, '_tmp_predictions.json'), 'w'), indent=1, default=float)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, '_tmp_predictions.csv'), index=False)
print(pd.DataFrame(rows)[['date', 'home', 'away', 'p_home', 'p_draw', 'p_away', 'xg_home', 'xg_away', 'p_over_2.5', 'p_btts_yes', 'top5_scores', 'confidence']].to_string())
print(json.dumps(meta['fitted'], default=float), meta['promoted_prior'])
for r in full: print(r['home'], r['away'], r['confidence_reason'], r['home_season_2627'], r['away_season_2627'], len(r['h2h_pl_since_2022']), r['home_last6_pts'], r['away_last6_pts'])
