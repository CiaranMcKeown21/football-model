"""
leagues.py - helpers for the La Liga / Serie A / Ligue 1 walk-forward backtest.

Reuses the PL engine unchanged (dcwf.DC, dcwf.walk_forward, dcwf.promoted_prior) and the PL
scoring code (evaluate.py); only the loader (file prefix) and the AH fair-line maths are new.
Data: data/raw/<CODE>_<season>.csv from football-data.co.uk (see data/SOURCES.md).
"""
import os
import numpy as np, pandas as pd
import dcwf

LEAGUES = {"SP1": "La Liga", "I1": "Serie A", "F1": "Ligue 1", "E0": "Premier League"}
LINE_GRID = np.arange(-20, 21) / 4.0      # home-perspective handicaps -5.0 .. +5.0


def load_league(code):
    """Same as dcwf.load_all() but for any football-data division code."""
    out = []
    for s in dcwf.SEASONS:
        d = pd.read_csv(os.path.join(dcwf.RAW, f"{code}_{s}.csv"), encoding="latin-1")
        d = d[d["HomeTeam"].notna() & d["FTHG"].notna()].copy()
        d["Date"] = pd.to_datetime(d["Date"], dayfirst=True)
        d["season"] = s
        keep = ["season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
        for c in ["HxG", "AxG"] + dcwf.ODDS_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
            keep.append(c)
        out.append(d[keep])
    df = pd.concat(out).sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    df["mid"] = df.season + "_" + df.Date.dt.strftime("%Y%m%d") + "_" + df.HomeTeam.str.replace(" ", "") + "_" + df.AwayTeam.str.replace(" ", "")
    assert df.mid.is_unique, code
    return df


def _settle_vec(margins, line, odds=2.0):
    """P&L per unit for the home side at handicap `line` for an array of goal margins (home-away)."""
    q = round(line * 4) % 2 == 1
    parts = [line - 0.25, line + 0.25] if q else [line]
    pnl = np.zeros(len(margins))
    for l in parts:
        v = margins + l
        pnl += np.where(v > 1e-9, odds - 1, np.where(v < -1e-9, -1.0, 0.0)) / len(parts)
    return pnl


_MARGINS = np.arange(-dcwf.MAX_GOALS, dcwf.MAX_GOALS + 1)
_SETTLE = np.array([_settle_vec(_MARGINS, L) for L in LINE_GRID])   # (lines, margins) at even money


def fair_line(M):
    """Quarter line at which the home side's commission-free expected return at decimal 2.00 is
    closest to zero; ties -> line nearer 0 (same definition as football-system/ahline.py)."""
    n = M.shape[0]
    md = np.zeros(len(_MARGINS))
    for i in range(n):
        for j in range(n):
            md[i - j + dcwf.MAX_GOALS] += M[i, j]
    ev = np.abs(_SETTLE @ md)
    order = np.lexsort((np.abs(LINE_GRID), np.round(ev, 12)))
    return float(LINE_GRID[order[0]])
