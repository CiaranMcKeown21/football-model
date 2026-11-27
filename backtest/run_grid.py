"""Run the walk-forward grid. Output: results/preds/<config>.csv (one row per match, OOS lambdas)."""
import itertools, os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import dcwf

OUT = os.path.join(dcwf.HERE, "results", "preds"); os.makedirs(OUT, exist_ok=True)
GRID = dict(hl=[60, 92, 180, 365], ha=["fitted", "shrunk50", "fixed"], rho=["fitted", "0"], lam=[1.0, 3.0, 10.0], alpha=[0.5])
ALPHA_2627 = [1.0, 0.0]   # xG exists only in 2026-27, so other alphas are run on 2026-27 only
START = "2223"
DF = dcwf.load_all()

def job(cfg):
    p = os.path.join(OUT, dcwf.config_name(cfg) + ".csv")
    if os.path.exists(p): return p
    r = dcwf.walk_forward(DF, cfg, START if cfg["alpha"] == 0.5 else "2627")
    m = dcwf.DC(np.log(2) / cfg["hl"], cfg["lam"], cfg["alpha"], dcwf.promoted_prior(DF, "2627"),
                *((cfg["ha"], 0.0) if cfg["ha"] in ("fitted", "fixed") else ("shrunk", float(cfg["ha"][6:]))),
                cfg["rho"] if cfg["rho"] == "fitted" else float(cfg["rho"])).fit(DF, "2026-11-27")
    lh, la = m.lambdas("Nott'm Forest", "Chelsea")
    tonight = pd.DataFrame([("TONIGHT_2627_20261127_Nott'mForest_Chelsea", "2026-11-27", lh, la, m.rho, m.h, m.converged)], columns=r.columns)
    pd.concat([r, tonight]).to_csv(p, index=False)
    return p

if __name__ == "__main__":
    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    cfgs += [dict(c, alpha=a) for c in list(cfgs) for a in ALPHA_2627]
    t = time.time()
    with Pool(8) as pool:
        for i, p in enumerate(pool.imap_unordered(job, cfgs)):
            if i % 20 == 0: print(i, len(cfgs), round(time.time() - t), flush=True)
    json.dump(GRID, open(os.path.join(dcwf.HERE, "results", "grid.json"), "w"), indent=1)
    print("done", len(cfgs), round(time.time() - t))
