"""
dc_model.py  -  Data Scientist agent, reusable football model (v1.0.0)

Dixon-Coles style model:
  log(lambda_home) = mu + home_adv + att[home] + dfn[away]
  log(lambda_away) = mu            + att[away] + dfn[home]
  (dfn > 0 means a team concedes MORE than average)

Fitting (two-stage, transparent):
  1. Ratings: time-decayed weighted Poisson likelihood with ridge (L2) shrinkage of every
     team's att/dfn towards a prior.  Prior = 0 (league average) for established teams and
     an empirically estimated "promoted-team prior" for teams promoted into the current season.
     Target for matches with xG available can be a blend: y = alpha*goals + (1-alpha)*xG.
  2. Dixon-Coles low-score correction rho: 1-D weighted max-likelihood on actual integer scores
     given the stage-1 lambdas.

NO bookmaker odds are used as inputs anywhere in this module.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MODEL_VERSION = "dc-xgblend-1.0.0"
MAX_GOALS = 10


def load_fd_csv(path, season):
    d = pd.read_csv(path)
    d = d[d["HomeTeam"].notna() & d["FTHG"].notna()].copy()
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True)
    d["season"] = season
    keep = ["season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    for c in ["HxG", "AxG", "AvgCH", "AvgCD", "AvgCA", "AvgH", "AvgD", "AvgA"]:
        d[c] = d[c] if c in d.columns else np.nan
        keep.append(c)
    return d[keep].reset_index(drop=True)


def promoted_teams(df, season, prev_season):
    cur = set(df.loc[df.season == season, "HomeTeam"]) | set(df.loc[df.season == season, "AwayTeam"])
    prev = set(df.loc[df.season == prev_season, "HomeTeam"]) | set(df.loc[df.season == prev_season, "AwayTeam"])
    return sorted(cur - prev)


def estimate_promoted_prior(df, seasons):
    """Empirical log-ratio of promoted teams' goals for/against per game vs league average
    in their first PL season, pooled over the given (season, prev_season) pairs."""
    att, dfn, n_teams = [], [], 0
    for s, p in seasons:
        sd = df[df.season == s]
        lg = (sd.FTHG.sum() + sd.FTAG.sum()) / (2 * len(sd))
        for t in promoted_teams(df, s, p):
            h, a = sd[sd.HomeTeam == t], sd[sd.AwayTeam == t]
            gp = len(h) + len(a)
            gf = (h.FTHG.sum() + a.FTAG.sum()) / gp
            ga = (h.FTAG.sum() + a.FTHG.sum()) / gp
            att.append(np.log(gf / lg)); dfn.append(np.log(ga / lg)); n_teams += 1
    return float(np.mean(att)), float(np.mean(dfn)), n_teams


class DixonColes:
    def __init__(self, xi=0.002, lam=5.0, alpha=0.5, priors=None):
        self.xi, self.lam, self.alpha = xi, lam, alpha
        self.priors = priors or {}          # team -> (att_prior, dfn_prior)

    def fit(self, df, ref_date):
        df = df[df.Date < ref_date].copy()
        teams = sorted(set(df.HomeTeam) | set(df.AwayTeam) | set(self.priors))
        self.teams = teams
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = df.HomeTeam.map(idx).values; ai = df.AwayTeam.map(idx).values
        days = (pd.Timestamp(ref_date) - df.Date).dt.days.values
        w = np.exp(-self.xi * days)
        gh, ga = df.FTHG.values.astype(float), df.FTAG.values.astype(float)
        hx, ax = df.HxG.values.astype(float), df.AxG.values.astype(float)
        hasx = ~np.isnan(hx) & ~np.isnan(ax)
        yh = np.where(hasx, self.alpha * gh + (1 - self.alpha) * np.nan_to_num(hx), gh)
        ya = np.where(hasx, self.alpha * ga + (1 - self.alpha) * np.nan_to_num(ax), ga)
        pa = np.array([self.priors.get(t, (0.0, 0.0))[0] for t in teams])
        pd_ = np.array([self.priors.get(t, (0.0, 0.0))[1] for t in teams])
        lam = self.lam

        def unpack(x):
            return x[0], x[1], x[2:2 + n], x[2 + n:]

        def f(x):
            mu, h, att, dfn = unpack(x)
            lh = np.exp(mu + h + att[hi] + dfn[ai]); la = np.exp(mu + att[ai] + dfn[hi])
            ll = w * (yh * np.log(lh) - lh + ya * np.log(la) - la)
            pen = lam * (np.sum((att - pa) ** 2) + np.sum((dfn - pd_) ** 2))
            rh = w * (yh - lh); ra = w * (ya - la)
            g = np.zeros_like(x)
            g[0] = -(rh.sum() + ra.sum()); g[1] = -rh.sum()
            gatt = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + 2 * lam * (att - pa)
            gdfn = -(np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + 2 * lam * (dfn - pd_)
            g[2:2 + n] = gatt; g[2 + n:] = gdfn
            return -ll.sum() + pen, g

        x0 = np.concatenate([[0.3, 0.2], pa, pd_])
        res = minimize(f, x0, jac=True, method="L-BFGS-B")
        self.mu, self.h, att, dfn = unpack(res.x)
        self.att = dict(zip(teams, att)); self.dfn = dict(zip(teams, dfn))
        # stage 2: rho on actual integer scores
        lh = np.exp(self.mu + self.h + att[hi] + dfn[ai]); la = np.exp(self.mu + att[ai] + dfn[hi])

        def nll_rho(r):
            t = np.ones_like(lh)
            m00 = (gh == 0) & (ga == 0); m01 = (gh == 0) & (ga == 1)
            m10 = (gh == 1) & (ga == 0); m11 = (gh == 1) & (ga == 1)
            t[m00] = 1 - lh[m00] * la[m00] * r; t[m01] = 1 + lh[m01] * r
            t[m10] = 1 + la[m10] * r; t[m11] = 1 - r
            if np.any(t <= 0):
                return 1e9
            return -np.sum(w * np.log(t))
        self.rho = minimize_scalar(nll_rho, bounds=(-0.2, 0.2), method="bounded").x
        self.n_train = len(df); self.eff_n = float(w.sum()); self.converged = bool(res.success)
        return self

    def lambdas(self, home, away):
        a = lambda t: self.att.get(t, self.priors.get(t, (0, 0))[0])
        d = lambda t: self.dfn.get(t, self.priors.get(t, (0, 0))[1])
        lh = np.exp(self.mu + self.h + a(home) + d(away)); la = np.exp(self.mu + a(away) + d(home))
        return lh, la

    def score_matrix(self, home, away):
        lh, la = self.lambdas(home, away)
        g = np.arange(MAX_GOALS + 1)
        M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        r = self.rho
        M[0, 0] *= 1 - lh * la * r; M[0, 1] *= 1 + lh * r; M[1, 0] *= 1 + la * r; M[1, 1] *= 1 - r
        return M / M.sum(), lh, la


def markets(M):
    g = np.arange(M.shape[0]); tot = g[:, None] + g[None, :]
    out = {"p_home": np.tril(M, -1).sum(), "p_draw": np.trace(M), "p_away": np.triu(M, 1).sum()}
    for line in (1.5, 2.5, 3.5):
        o = M[tot > line].sum(); out[f"p_over_{line}"] = o; out[f"p_under_{line}"] = 1 - o
    out["p_btts_yes"] = M[1:, 1:].sum(); out["p_btts_no"] = 1 - out["p_btts_yes"]
    flat = [((i, j), M[i, j]) for i in range(M.shape[0]) for j in range(M.shape[1])]
    flat.sort(key=lambda z: -z[1])
    out["top_scores"] = [(f"{i}-{j}", float(p)) for (i, j), p in flat[:5]]
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in out.items()}


def logloss_brier(P, res):
    """P: (n,3) probs for H,D,A; res: array of 'H','D','A'."""
    Y = np.stack([(res == k).astype(float) for k in "HDA"], 1)
    P = np.clip(P, 1e-12, 1)
    ll = -np.mean(np.log((P * Y).sum(1)))
    br = np.mean(((P - Y) ** 2).sum(1))
    return float(ll), float(br)


# --- Asian-handicap fair line (shared implementation: football-system/ahline.py) --------------
# Added 2026-11-27 for the AH line-comparison workflow. Does NOT change any prediction or MODEL_VERSION.
def _import_ahline():
    import os, sys, importlib
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("FSYS_DIR"), os.path.join(here, "..", "system"), "/workspace/football-system"):
        if p and os.path.exists(os.path.join(p, "ahline.py")) and p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("ahline")


def fair_ah_line(M):
    """Fair home-perspective AH line from a score matrix: the quarter line where the home side's
    commission-free expected return at evens is closest to zero. Returns dict(line, home_price,
    home_cover_prob, ev_at_evens). Use ahline.cover_prob(M, line) for the probability at any other line."""
    return _import_ahline().fair_line(M)
