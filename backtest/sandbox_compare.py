"""Load the TEST-slice walk-forward predictions of DS:v0.1-settings and the best grid config into a
SEPARATE sandbox DB (results/backtest_SANDBOX.db - never the live football.db) and run fsys compare-models.
Prediction timestamps = the week's fit reference date (00:00Z, before every kickoff in that week)."""
import os, sys, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fsys, dcwf, evaluate as ev
RES = os.path.join(dcwf.HERE, "results"); DB = os.path.join(RES, "backtest_SANDBOX.db")
if os.path.exists(DB): os.remove(DB)
fsys.init_db(DB); con = fsys.connect(DB)
sel = json.load(open(os.path.join(RES, "selection.json")))
models = {"DS:v0.1-wf": ev.BASE_CFG, "BT:best-wf": sel["best_config"]}
for k, cfg in models.items():
    n, v = k.split(":"); fsys.add_model(con, n, v, f"walk-forward replay of {cfg}", {"config": cfg}, None, "candidate", "backtest")
df = dcwf.load_all()
tables = {k: ev.build(df, os.path.join(RES, "preds", cfg + ".csv")) for k, cfg in models.items()}
base = tables["DS:v0.1-wf"]; base = base[base.season.isin(ev.TEST)]
fid = {}
for _, r in base.iterrows():
    t = r.get("Time") if "Time" in r else None
    ko = f"{r.Date.date()}T{'15:00'}:00Z"
    fid[r.mid] = fsys.add_fixture(con, "Premier League", r.HomeTeam, r.AwayTeam, ko, "FT", r.season, external_ref=r.mid, actor="backtest")
    fsys.add_result(con, fid[r.mid], int(r.FTHG), int(r.FTAG), "football-data.co.uk", actor="backtest")
for k, d in tables.items():
    d = d[d.mid.isin(fid)]
    for _, r in d.iterrows():
        at = f"{r.fit_ref}T00:00:00Z"
        for s, p in (("HOME", r.mH), ("DRAW", r.mD), ("AWAY", r.mA)):
            fsys.add_prediction(con, fid[r.mid], "1X2", s, None, float(p), k, "backtest", at=at)
        fsys.add_prediction(con, fid[r.mid], "OU", "OVER", 2.5, float(r.mO), k, "backtest", at=at)
        fsys.add_prediction(con, fid[r.mid], "OU", "UNDER", 2.5, float(1 - r.mO), k, "backtest", at=at)
out = fsys.compare_models(con, "DS:v0.1-wf", "BT:best-wf", min_n=100)
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(RES, "sandbox_compare_models.json"), "w"), indent=1)
