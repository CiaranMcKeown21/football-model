#!/usr/bin/env python3
"""Build a clearly-labelled SYNTHETIC test DB (tests/test_synthetic.db). Never point this at football.db."""
import math, os, random, sys, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import fsys

def poisson_pmf(k, lam): return math.exp(-lam) * lam ** k / math.factorial(k)

def market_probs(lh, la, maxg=10):
    m = [[poisson_pmf(i, lh) * poisson_pmf(j, la) for j in range(maxg)] for i in range(maxg)]
    P = lambda f: sum(m[i][j] for i in range(maxg) for j in range(maxg) if f(i, j))
    return {("1X2", "HOME", None): P(lambda i, j: i > j), ("1X2", "DRAW", None): P(lambda i, j: i == j),
            ("1X2", "AWAY", None): P(lambda i, j: i < j), ("OU", "OVER", 2.5): P(lambda i, j: i + j > 2.5),
            ("OU", "UNDER", 2.5): P(lambda i, j: i + j < 2.5), ("BTTS", "YES", None): P(lambda i, j: i > 0 and j > 0),
            ("BTTS", "NO", None): P(lambda i, j: not (i > 0 and j > 0)), ("AH", "HOME", -1.5): P(lambda i, j: i - j > 1.5),
            ("AH", "AWAY", 1.5): P(lambda i, j: j - i + 1.5 > 0)}

def rpois(lam, rng):
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L: return k
        k += 1

def noisy(probs, sd, rng):
    """perturb each market's probs in logit space and renormalise per market group."""
    out = {}
    groups = {}
    for k in probs: groups.setdefault((k[0], fsys.canon_line(k[0], k[1], k[2])), []).append(k)
    for keys in groups.values():
        v = {k: math.exp(math.log(max(probs[k], 1e-4)) + rng.gauss(0, sd)) for k in keys}
        t = sum(v.values()); out.update({k: x / t for k, x in v.items()})
    return out

def build(path, seed=7, n_weeks=14):
    if os.path.exists(path): os.remove(path)
    rng = random.Random(seed)
    con = fsys.init_db(path)
    comps = ["Premier League", "FA Cup", "Champions League", "Europa League"]
    teams = [f"SYNTHETIC Team {i:02d}" for i in range(1, 21)]
    strength = {t: rng.gauss(0, 0.35) for t in teams}
    v1 = fsys.add_model(con, "SYN-poisson", "1.0", "SYNTHETIC baseline: noisy Poisson", {"noise_sd": 0.45},
                        "2026-08-01", "active", at="2026-08-01")
    v2 = fsys.add_model(con, "SYN-poisson", "1.1", "SYNTHETIC candidate: less noisy", {"noise_sd": 0.08},
                        "2026-09-15", "candidate", at="2026-09-15")
    books = {"SYN-BookA": 0.05, "SYN-BookB": 0.07, "SYN-BookC": 0.09}
    start = dt.datetime(2026, 8, 22, 15, tzinfo=dt.timezone.utc)
    fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")
    nfx = 0
    for w in range(n_weeks):
        for k in range(16):
            h, a = rng.sample(teams, 2); comp = comps[k % 4]
            ko = start + dt.timedelta(days=7 * w + (k % 3), hours=rng.choice([0, 2, 4]))
            fid = fsys.add_fixture(con, comp, h, a, fmt(ko), season="SYN-2026", actor="SYNTHETIC")
            nfx += 1
            lh = math.exp(0.25 + strength[h] - strength[a] + (0.1 if comp == "Premier League" else 0))
            la = math.exp(0.05 + strength[a] - strength[h])
            true = market_probs(lh, la)
            m1, m2 = noisy(true, 0.45, rng), noisy(true, 0.08, rng)
            pt = fmt(ko - dt.timedelta(hours=20))
            pids = {}
            for key in true:
                pids[key] = fsys.add_prediction(con, fid, key[0], key[1], key[2], round(m1[key], 4), v1, "statistician", at=pt)[0]
                if ko >= start + dt.timedelta(days=21):  # candidate only predicts after its training cut-off
                    fsys.add_prediction(con, fid, key[0], key[1], key[2], round(m2[key], 4), v2, "statistician", at=pt)
            # odds: opening (noisier) and closing (sharper)
            open_t, close_t = fmt(ko - dt.timedelta(hours=24)), fmt(ko - dt.timedelta(minutes=5))
            opening = {}
            for bk, margin in books.items():
                o_noisy, c_noisy = noisy(true, 0.12, rng), noisy(true, 0.04, rng)
                for key in true:
                    oo = max(1.01, round(1 / (o_noisy[key] * (1 + margin)), 2))
                    co = max(1.01, round(1 / (c_noisy[key] * (1 + margin)), 2))
                    opening[(bk, key)] = (fsys.add_odds(con, fid, key[0], key[1], key[2], bk, oo, open_t, source="SYNTHETIC"), oo)
                    fsys.add_odds(con, fid, key[0], key[1], key[2], bk, co, close_t, source="SYNTHETIC")
            fsys.mark_closing(con, fid)
            fsys.add_report(con, "statistician", f"SYNTHETIC: xG model lambdas {lh:.2f}/{la:.2f}", fid, "SYN stats", at=pt)
            fsys.add_report(con, "match_intelligence", "SYNTHETIC: no notable team news", fid, "SYN news", at=pt)
            # strategist: best edge across books vs model v1 at opening
            best = None
            for (bk, key), (oid, oo) in opening.items():
                ev = m1[key] * oo - 1
                if ev > 0.05 and (best is None or ev > best[0]): best = (ev, bk, key, oid, oo)
            if best:
                ev, bk, key, oid, oo = best
                rid = fsys.recommend(con, fid, key[0], key[1], key[2], bk, oo, 1.0, model=v1, prediction_id=pids[key],
                                     odds_id=oid, rationale=f"SYNTHETIC EV {ev:+.3f}", at=fmt(ko - dt.timedelta(hours=19)))
                if rng.random() < 0.85:
                    fsys.decide(con, rid, "approved", "SYNTHETIC approve", at=fmt(ko - dt.timedelta(hours=18)))
                else:
                    fsys.decide(con, rid, "rejected", "SYNTHETIC reject: conflicting team news", at=fmt(ko - dt.timedelta(hours=18)))
            if w == n_weeks - 1 and k >= 12:
                continue  # leave a few fixtures unplayed / trades open
            if k == 5 and w == 3:
                fsys.set_fixture_status(con, fid, "CANCELLED"); continue
            fsys.add_result(con, fid, rpois(lh, rng), rpois(la, rng), "SYNTHETIC", at=fmt(ko + dt.timedelta(hours=2)))
        fsys.settle(con, at=fmt(start + dt.timedelta(days=7 * w + 3)))
    fsys.add_experiment(con, "SYN: lower-noise Poisson v1.1", "SYNTHETIC: v1.1 improves Brier out-of-sample", v1, v2,
                        "2026-09-15", "statistician")
    fsys.add_experiment(con, "SYN: home-advantage tweak", "SYNTHETIC: no model attached yet", None, None, None, "statistician")
    return con, nfx

if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "test_SYNTHETIC.db")
    assert "football.db" not in p
    con, n = build(p); print(f"SYNTHETIC test DB written: {p} ({n} fixtures)")
