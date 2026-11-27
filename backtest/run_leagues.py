"""
run_leagues.py - walk-forward grid for La Liga (SP1), Serie A (I1), Ligue 1 (F1).

Same grid / engine as run_grid.py for the PL (half-life 60/92/180/365 x HA fitted/shrunk50/fixed
x rho fitted/0 x ridge 1/3/10, alpha 0.5 = 72 configs per league).  Each match-week is predicted by
a model fitted only on matches dated before that week.  Output:
  results/leagues/<CODE>/preds/<config>.csv
Then run evaluate_leagues.py and summarize_leagues.py (or ./run_leagues.sh).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import itertools, json, sys, time
from multiprocessing import Pool
import dcwf, leagues

GRID = dict(hl=[60, 92, 180, 365], ha=["fitted", "shrunk50", "fixed"], rho=["fitted", "0"], lam=[1.0, 3.0, 10.0], alpha=[0.5])
START = "2223"
CODES = sys.argv[1:] or ["SP1", "I1", "F1"]
OUTROOT = os.path.join(dcwf.HERE, "results", "leagues")
_DF = {}


def job(arg):
    code, cfg = arg
    out = os.path.join(OUTROOT, code, "preds"); os.makedirs(out, exist_ok=True)
    p = os.path.join(out, dcwf.config_name(cfg) + ".csv")
    if os.path.exists(p): return p
    if code not in _DF: _DF[code] = leagues.load_league(code)
    dcwf.walk_forward(_DF[code], cfg, START).to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    return p


if __name__ == "__main__":
    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(c, cfg) for c in CODES for cfg in cfgs]
    t = time.time()
    with Pool(8) as pool:
        for i, p in enumerate(pool.imap_unordered(job, jobs)):
            if i % 24 == 0: print(i, len(jobs), round(time.time() - t), flush=True)
    os.makedirs(OUTROOT, exist_ok=True)
    json.dump(GRID, open(os.path.join(OUTROOT, "grid.json"), "w"), indent=1)
    print("done", len(jobs), round(time.time() - t))
