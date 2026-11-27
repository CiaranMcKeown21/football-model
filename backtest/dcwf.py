"""
dcwf.py - walk-forward (strictly out-of-sample) Dixon-Coles backtest engine.

Model = the Data Scientist's DS-v0.1 / dc-xgblend-1.0.0 (copied from
data-scientist/model/dc_model.py, same likelihood, ridge and promoted-team prior),
extended with switches for:
  * ha_mode: 'fitted' (DS default) | 'shrunk' (ridge towards long-run h0) | 'fixed' (h = h0)
  * rho_mode: 'fitted' (DS default) | a float (fixed rho, e.g. 0.0 = plain Poisson)
h0 = log(total home goals / total away goals) over the training matches, unweighted,
excluding behind-closed-doors matches (2020-06-01 .. 2021-05-31).

No bookmaker odds are used to fit anything.  Every prediction for a match-week is
made from a model fitted only on matches with Date < first match of that week.
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
SEASONS = ['1819', '1920', '2021', '2122', '2223', '2324', '2425', '2526', '2627']
PREV = {s: SEASONS[i - 1] for i, s in enumerate(SEASONS) if i}
MAX_GOALS = 10
ODDS_COLS = ["AvgH", "AvgD", "AvgA", "AvgCH", "AvgCD", "AvgCA", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
             "BFEH", "BFED", "BFEA", "BFECH", "BFECD", "BFECA",
             "Avg>2.5", "Avg<2.5", "AvgC>2.5", "AvgC<2.5", "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
             "BFE>2.5", "BFE<2.5", "BFEC>2.5", "BFEC<2.5",
             "AHh", "AvgAHH", "AvgAHA", "AHCh", "AvgCAHH", "AvgCAHA", "PAHH", "PAHA", "PCAHH", "PCAHA",
             "BFEAHH", "BFEAHA", "BFECAHH", "BFECAHA"]


def load_all(paths=None):
    """paths: optional {season: csv_path} overrides (e.g. a refreshed current-season file); default data/raw/E0_<s>.csv."""
    out = []
    paths = paths or {}
    for s in SEASONS:
        d = pd.read_csv(paths.get(s, os.path.join(RAW, f"E0_{s}.csv")), encoding="latin-1")
        d = d[d["HomeTeam"].notna() & d["FTHG"].notna()].copy()
        d["Date"] = pd.to_datetime(d["Date"], dayfirst=True)
        d["season"] = s
        keep = ["season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
        for c in ["HxG", "AxG"] + ODDS_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
            keep.append(c)
        out.append(d[keep])
    df = pd.concat(out).sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    df["mid"] = df.season + "_" + df.Date.dt.strftime("%Y%m%d") + "_" + df.HomeTeam.str.replace(" ", "") + "_" + df.AwayTeam.str.replace(" ", "")
    return df


def teams_in(df, s):
    sd = df[df.season == s]
    return set(sd.HomeTeam) | set(sd.AwayTeam)


def promoted_prior(df, season):
    """DS method: mean log-ratio of promoted sides' first-season GF/GA vs league average,
    pooled over seasons strictly before `season` (no leakage)."""
    att, dfn = [], []
    for s in SEASONS:
        if s >= season or s not in PREV:
            continue
        sd = df[df.season == s]
        lg = (sd.FTHG.sum() + sd.FTAG.sum()) / (2 * len(sd))
        for t in sorted(teams_in(df, s) - teams_in(df, PREV[s])):
            h, a = sd[sd.HomeTeam == t], sd[sd.AwayTeam == t]
            gp = len(h) + len(a)
            att.append(np.log((h.FTHG.sum() + a.FTAG.sum()) / gp / lg))
            dfn.append(np.log((h.FTAG.sum() + a.FTHG.sum()) / gp / lg))
    pa, pdn = float(np.mean(att)), float(np.mean(dfn))
    prom = sorted(teams_in(df, season) - teams_in(df, PREV[season]))
    return {t: (pa, pdn) for t in prom}


class DC:
    def __init__(self, xi, lam=1.0, alpha=0.5, priors=None, ha_mode="fitted", ha_lam=0.0, rho_mode="fitted",
                 lookback_days=1460):
        self.xi, self.lam, self.alpha = xi, lam, alpha
        self.priors = priors or {}
        self.ha_mode, self.ha_lam, self.rho_mode = ha_mode, ha_lam, rho_mode
        self.lookback = lookback_days

    def fit(self, df, ref_date):
        ref_date = pd.Timestamp(ref_date)
        df = df[(df.Date < ref_date) & (df.Date >= ref_date - pd.Timedelta(days=self.lookback))]
        bcd = (df.Date >= "2020-06-01") & (df.Date <= "2021-05-31")
        nb = df[~bcd]
        self.h0 = float(np.log(nb.FTHG.sum() / nb.FTAG.sum()))
        teams = sorted(set(df.HomeTeam) | set(df.AwayTeam) | set(self.priors))
        idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
        hi = df.HomeTeam.map(idx).values; ai = df.AwayTeam.map(idx).values
        days = (ref_date - df.Date).dt.days.values
        w = np.exp(-self.xi * days)
        gh, ga = df.FTHG.values.astype(float), df.FTAG.values.astype(float)
        hx, ax = df.HxG.values.astype(float), df.AxG.values.astype(float)
        hasx = ~np.isnan(hx) & ~np.isnan(ax)
        yh = np.where(hasx, self.alpha * gh + (1 - self.alpha) * np.nan_to_num(hx), gh)
        ya = np.where(hasx, self.alpha * ga + (1 - self.alpha) * np.nan_to_num(ax), ga)
        pa = np.array([self.priors.get(t, (0.0, 0.0))[0] for t in teams])
        pd_ = np.array([self.priors.get(t, (0.0, 0.0))[1] for t in teams])
        lam, h0 = self.lam, self.h0
        hl = {"fitted": 0.0, "shrunk": self.ha_lam, "fixed": 1e7}[self.ha_mode]

        def f(x):
            mu, h, att, dfn = x[0], x[1], x[2:2 + n], x[2 + n:]
            lh = np.exp(mu + h + att[hi] + dfn[ai]); la = np.exp(mu + att[ai] + dfn[hi])
            ll = w * (yh * np.log(lh) - lh + ya * np.log(la) - la)
            pen = lam * (np.sum((att - pa) ** 2) + np.sum((dfn - pd_) ** 2)) + hl * (h - h0) ** 2
            rh = w * (yh - lh); ra = w * (ya - la)
            g = np.zeros_like(x)
            g[0] = -(rh.sum() + ra.sum()); g[1] = -rh.sum() + 2 * hl * (h - h0)
            g[2:2 + n] = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + 2 * lam * (att - pa)
            g[2 + n:] = -(np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + 2 * lam * (dfn - pd_)
            return -ll.sum() + pen, g

        x0 = np.concatenate([[0.3, h0], pa, pd_])
        if self.ha_mode == "fixed":
            # optimise without h, h pinned at h0
            def f2(z):
                x = np.concatenate([[z[0], h0], z[1:]]); v, g = f(x)
                return v, np.concatenate([[g[0]], g[2:]])
            res = minimize(f2, np.concatenate([[0.3], x0[2:]]), jac=True, method="L-BFGS-B")
            xs = np.concatenate([[res.x[0], h0], res.x[1:]])
        else:
            res = minimize(f, x0, jac=True, method="L-BFGS-B"); xs = res.x
        self.mu, self.h = xs[0], xs[1]; att, dfn = xs[2:2 + n], xs[2 + n:]
        self.att = dict(zip(teams, att)); self.dfn = dict(zip(teams, dfn))
        lh = np.exp(self.mu + self.h + att[hi] + dfn[ai]); la = np.exp(self.mu + att[ai] + dfn[hi])
        if self.rho_mode == "fitted":
            m00 = (gh == 0) & (ga == 0); m01 = (gh == 0) & (ga == 1); m10 = (gh == 1) & (ga == 0); m11 = (gh == 1) & (ga == 1)
            def nll(r):
                t = np.ones_like(lh)
                t[m00] = 1 - lh[m00] * la[m00] * r; t[m01] = 1 + lh[m01] * r; t[m10] = 1 + la[m10] * r; t[m11] = 1 - r
                return 1e9 if np.any(t <= 0) else -np.sum(w * np.log(t))
            self.rho = float(minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded").x)
        else:
            self.rho = float(self.rho_mode)
        self.converged = bool(res.success); self.n_train = len(df); self.eff_n = float(w.sum())
        return self

    def lambdas(self, home, away):
        a = lambda t: self.att.get(t, self.priors.get(t, (0, 0))[0])
        d = lambda t: self.dfn.get(t, self.priors.get(t, (0, 0))[1])
        return (float(np.exp(self.mu + self.h + a(home) + d(away))), float(np.exp(self.mu + a(away) + d(home))))


def score_matrix(lh, la, rho):
    g = np.arange(MAX_GOALS + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    M[0, 0] *= 1 - lh * la * rho; M[0, 1] *= 1 + lh * rho; M[1, 0] *= 1 + la * rho; M[1, 1] *= 1 - rho
    return M / M.sum()


def ah_unit_return(margin_plus_line):
    """Net return per unit at decimal odds o is computed by caller; here: fraction won/lost.
    Returns (win_frac, lose_frac) for a single (non-quarter) line value v = margin + line."""
    v = margin_plus_line
    if v > 1e-9: return 1.0, 0.0
    if v < -1e-9: return 0.0, 1.0
    return 0.0, 0.0  # push


def ah_settle(margin, line, odds, commission=0.0):
    """P&L per 1 unit staked on a side whose goal margin (own - opp) is `margin`, handicap `line`."""
    eff = 1 + (odds - 1) * (1 - commission)
    q = round(line * 4) % 2 == 1  # quarter line
    parts = [line - 0.25, line + 0.25] if q else [line]
    pnl = 0.0
    for l in parts:
        w, lo = ah_unit_return(margin + l)
        pnl += (w * (eff - 1) - lo) / len(parts)
    return pnl


def ah_ev(M, line_home, odds, side, commission=0.0):
    """Expected P&L per unit for AH bet; side 'H' uses line_home, 'A' uses -line_home."""
    n = M.shape[0]; ev = 0.0
    for i in range(n):
        for j in range(n):
            if M[i, j] < 1e-12: continue
            if side == "H": ev += M[i, j] * ah_settle(i - j, line_home, odds, commission)
            else: ev += M[i, j] * ah_settle(j - i, -line_home, odds, commission)
    return ev


def fair_ah_line(M):
    """Fair home-perspective AH line from a score matrix (shared implementation in ../ahline.py)."""
    import sys
    p = os.path.dirname(HERE)
    if p not in sys.path:
        sys.path.insert(0, p)
    import ahline
    return ahline.fair_line(M)


def config_name(c):
    return f"hl{c['hl']}_ha{c['ha']}_rho{c['rho']}_lam{c['lam']}_a{c['alpha']}"


def walk_forward(df, cfg, start_season, end_season=None):
    """Predict every match in seasons [start_season, end_season] week by week (W-THU),
    each week fitted only on data strictly before the week's first match."""
    xi = np.log(2) / cfg["hl"]
    ha_mode, ha_lam = (cfg["ha"], 0.0) if cfg["ha"] in ("fitted", "fixed") else ("shrunk", float(cfg["ha"].replace("shrunk", "")))
    rho = cfg["rho"] if cfg["rho"] == "fitted" else float(cfg["rho"])
    tgt = df[(df.season >= start_season) & (df.season <= (end_season or SEASONS[-1]))]
    rows = []
    for season, sdf in tgt.groupby("season"):
        pri = promoted_prior(df, season)
        for _, grp in sdf.groupby(sdf.Date.dt.to_period("W-THU")):
            ref = grp.Date.min()
            m = DC(xi, cfg["lam"], cfg["alpha"], pri, ha_mode, ha_lam, rho).fit(df, ref)
            for _, r in grp.iterrows():
                lh, la = m.lambdas(r.HomeTeam, r.AwayTeam)
                rows.append((r.mid, str(ref.date()), lh, la, m.rho, m.h, m.converged))
    return pd.DataFrame(rows, columns=["mid", "fit_ref", "lh", "la", "rho", "h", "conv"])
