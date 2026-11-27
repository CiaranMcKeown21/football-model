"""ahline.py - Asian-handicap fair-line maths shared by fsys.py, DS:v0.1 (dc_model.py),
DS:v0.2-wf (backtest/dcwf.py), daily_lines.py and the AH backfill.

Standard library only (works on numpy arrays or nested lists).

Conventions
-----------
* Lines are HOME-perspective handicaps in quarter-goal steps: -0.5 means the home side
  gives half a goal; +0.25 means the home side receives a quarter.
* Quarter lines (x.25 / x.75) split the stake over the two neighbouring half/whole lines.
* "Fair line" = the quarter line at which the home side's commission-free expected return
  at even money (decimal 2.00) is closest to zero.  Ties -> the line nearer to 0.
* "Cover probability" at a line = 1 / fair decimal price at that line, i.e. the
  break-even probability that is directly comparable with 1/decimal odds (it folds
  pushes and half results in correctly).
"""
import math

MAX_GOALS = 10
LINE_GRID = [x / 4 for x in range(-20, 21)]   # -5.0 .. +5.0
OUTCOMES = ("WIN", "HALF_WIN", "PUSH", "HALF_LOSS", "LOSS")


def is_quarter_step(line):
    return abs(line * 4 - round(line * 4)) < 1e-9


def fmt_line(x):
    if x is None:
        return ""
    x = round(x * 4) / 4
    return "0" if x == 0 else f"{x:+g}"


# ----------------------------------------------------------------------------- score model
def poisson_pmf(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def dc_matrix(lh, la, rho=0.0, max_goals=MAX_GOALS):
    """Dixon-Coles score matrix M[i][j] = P(home i, away j), renormalised."""
    ph = [poisson_pmf(i, lh) for i in range(max_goals + 1)]
    pa = [poisson_pmf(j, la) for j in range(max_goals + 1)]
    M = [[ph[i] * pa[j] for j in range(max_goals + 1)] for i in range(max_goals + 1)]
    r = rho or 0.0
    M[0][0] *= 1 - lh * la * r; M[0][1] *= 1 + lh * r; M[1][0] *= 1 + la * r; M[1][1] *= 1 - r
    s = sum(map(sum, M))
    return [[v / s for v in row] for row in M]


def margin_dist(M):
    """{home goals - away goals: probability} from a score matrix (numpy or nested lists)."""
    d = {}
    for i, row in enumerate(M):
        for j, p in enumerate(row):
            p = float(p)
            if p > 0:
                d[i - j] = d.get(i - j, 0.0) + p
    return d


def _dist(x):
    return x if isinstance(x, dict) else margin_dist(x)


# ----------------------------------------------------------------------------- settlement
def ah_outcome(home_goals, away_goals, line, side="HOME"):
    """WIN / HALF_WIN / PUSH / HALF_LOSS / LOSS for a HOME-perspective `line`, backing `side`."""
    m = home_goals - away_goals
    return _outcome_for_margin(m if side == "HOME" else -m, line if side == "HOME" else -line)


def _outcome_for_margin(margin, line):
    q = round(line * 4)
    parts = [line] if q % 2 == 0 else [line - 0.25, line + 0.25]
    s = sorted(1 if margin + l > 1e-9 else -1 if margin + l < -1e-9 else 0 for l in parts)
    if len(s) == 1:
        return {1: "WIN", 0: "PUSH", -1: "LOSS"}[s[0]]
    return {(1, 1): "WIN", (0, 1): "HALF_WIN", (0, 0): "PUSH", (-1, 0): "HALF_LOSS", (-1, -1): "LOSS"}[tuple(s)]


def outcome_return(outcome, odds=2.0, commission=0.0):
    """Net P&L per 1 unit staked (commission on net winnings only)."""
    w = (odds - 1) * (1 - commission)
    return {"WIN": w, "HALF_WIN": w / 2, "PUSH": 0.0, "VOID": 0.0, "HALF_LOSS": -0.5, "LOSS": -1.0}[outcome]


def outcome_probs(dist, line, side="HOME"):
    """{outcome: probability} for backing `side` at HOME-perspective `line`."""
    dist = _dist(dist)
    out = {o: 0.0 for o in OUTCOMES}
    for m, p in dist.items():
        mm, ll = (m, line) if side == "HOME" else (-m, -line)
        out[_outcome_for_margin(mm, ll)] += p
    return out


def expected_return(dist, line, odds=2.0, commission=0.0, side="HOME"):
    """Expected net P&L per unit staked on `side` at `line` and decimal `odds`."""
    return sum(p * outcome_return(o, odds, commission) for o, p in outcome_probs(dist, line, side).items())


def fair_price(dist, line, side="HOME"):
    """Commission-free break-even decimal odds for `side` at `line` (None if it can't win)."""
    o = outcome_probs(dist, line, side)
    win = o["WIN"] + o["HALF_WIN"] / 2
    lose = o["LOSS"] + o["HALF_LOSS"] / 2
    if win <= 0:
        return None
    return 1 + lose / win


def cover_prob(dist, line, side="HOME"):
    """Break-even probability = 1/fair price (comparable with 1/decimal odds)."""
    fp = fair_price(dist, line, side)
    return 0.0 if fp is None else 1 / fp


def fair_line(M_or_dist, grid=LINE_GRID):
    """Quarter line where the home side's commission-free expected return at evens is closest
    to zero.  Returns dict(line, home_price, home_cover_prob, ev_at_evens)."""
    dist = _dist(M_or_dist)
    best = None
    for l in grid:
        ev = expected_return(dist, l, 2.0, 0.0, "HOME")
        key = (round(abs(ev), 12), abs(l))
        if best is None or key < best[0]:
            best = (key, l, ev)
    l = best[1]
    return {"line": l, "home_price": fair_price(dist, l), "home_cover_prob": cover_prob(dist, l), "ev_at_evens": best[2]}


def fair_line_from_lambdas(lh, la, rho=0.0, max_goals=MAX_GOALS):
    return fair_line(dc_matrix(lh, la, rho, max_goals))


# ----------------------------------------------------------------------------- market side
def implied_home_prob(back_home=None, lay_home=None, back_away=None, lay_away=None):
    """Betfair home-cover implied probability at a line, and the method used.
    Preference: margin-free from home & away BACK prices; else 1/mid(back,lay) home; else 1/back home."""
    if back_home and back_away:
        ih, ia = 1 / back_home, 1 / back_away
        return ih / (ih + ia), "margin_free_back_home_away"
    if back_home and lay_home:
        return 2 / (back_home + lay_home), "mid_back_lay_home"
    if back_home:
        return 1 / back_home, "back_home"
    if back_away and lay_away:
        return 1 - 2 / (back_away + lay_away), "mid_back_lay_away"
    if back_away:
        return 1 - 1 / back_away, "back_away"
    return None, None


def flag_for_gap(gap_goals):
    if gap_goals is None:
        return ""
    g = abs(gap_goals)
    return "FLAG" if g >= 0.5 - 1e-9 else "WATCH" if g >= 0.25 - 1e-9 else ""
