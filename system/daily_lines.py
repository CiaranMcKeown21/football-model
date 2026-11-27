#!/usr/bin/env python3
"""daily_lines.py - model fair Asian-handicap lines for a day's fixtures, for every supported league.

For each league that has fixtures on DATE, fits BOTH models on that league's own data only
(all matches strictly before DATE) and prints/saves the fair AH line per fixture:
  * DS:v0.1     - Data Scientist's dc-xgblend-1.0.0 (data-scientist/model/dc_model.py): half-life ~92d
                  (xi=0.0075), ridge 1.0, alpha 0.5 (goals/xG blend), fitted home adv, fitted rho,
                  trained on 2023-24 onward, promoted-team prior.
  * DS:v0.2-wf  - backtest/dcwf.py candidate hl180_hafixed_rhofitted_lam3.0_a0.5: half-life 180d,
                  home advantage fixed at the long-run level (x1.19 for the PL now), ridge 3, alpha 0.5.
Fair line = quarter line where the home side's commission-free expected return at evens is closest
to 0 (shared function: ahline.fair_line). NO bookmaker odds are used as model inputs.

Data: football-data.co.uk (https://www.football-data.co.uk/mmz4281/<season>/<DIV>.csv).
  PL past seasons: backtest/data/raw/E0_<s>.csv (frozen backtest inputs, untouched).
  Other leagues' past seasons: backtest/data/live/hist/<DIV>_<s>.csv (downloaded once).
  Current season (all leagues): re-downloaded every run to backtest/data/live/<DIV>_<s>_<UTCstamp>.csv
  unless --no-refresh. Every download is logged with URL, UTC time and SHA256 in
  backtest/data/live/SOURCES_live.csv.

Fixtures: from football.db (fixtures whose kickoff_utc date == DATE; competition code picks the league),
or --fixtures CSV with columns [competition,]date,home,away[,fixture_id] (football-data or DB team names;
competition defaults to PL).

Usage: python3 daily_lines.py 2026-11-28 [--leagues PL,LaLiga] [--fixtures f.csv] [--no-refresh] [--out DIR]
"""
import argparse, csv, datetime as dt, hashlib, json, os, sqlite3, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "backtest"))
DS_DIR = os.environ.get("DS_MODEL_DIR", "/cursor/stores/store-32caf9da-4f9f-443b-8ee5-990ebcbe7855/data-scientist/model")
if not os.path.isdir(DS_DIR):
    DS_DIR = os.path.join(HERE, "..", "model")          # repo layout
sys.path.insert(0, DS_DIR)
import numpy as np, pandas as pd
import ahline, dcwf
import dc_model

LEAGUES = {"PL": ("E0", "Premier League"), "LaLiga": ("SP1", "La Liga"), "SerieA": ("I1", "Serie A"), "Ligue1": ("F1", "Ligue 1")}
COMP_TO_CODE = {name: code for code, (_, name) in LEAGUES.items()}
URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
RAW = os.path.join(HERE, "backtest", "data", "raw")
LIVE = os.path.join(HERE, "backtest", "data", "live")
SOURCES = os.path.join(LIVE, "SOURCES_live.csv")
V01 = dict(xi=0.0075, lam=1.0, alpha=0.5, first_season="2324")        # DS-v0.1 published hyperparameters
V02 = dict(hl=180, lam=3.0, alpha=0.5, ha="fixed", rho="fitted")      # DS:v0.2-wf
# DB / common names -> football-data.co.uk names (only used when the DB name is not already a football-data name)
NAME_MAP = {"Nottingham Forest": "Nott'm Forest", "Manchester United": "Man United", "Manchester City": "Man City",
            "Wolverhampton Wanderers": "Wolves", "Newcastle United": "Newcastle", "Tottenham Hotspur": "Tottenham",
            "Brighton & Hove Albion": "Brighton", "Brighton and Hove Albion": "Brighton", "West Ham United": "West Ham",
            "Leeds United": "Leeds", "Ipswich Town": "Ipswich", "Hull City": "Hull", "Coventry City": "Coventry",
            "AFC Bournemouth": "Bournemouth", "Leicester City": "Leicester", "Sheffield Utd": "Sheffield United",
            "Atletico Madrid": "Ath Madrid", "Atlético Madrid": "Ath Madrid", "Athletic Bilbao": "Ath Bilbao",
            "Athletic Club": "Ath Bilbao", "Real Sociedad": "Sociedad", "Real Betis": "Betis", "Celta Vigo": "Celta",
            "Rayo Vallecano": "Vallecano", "Espanyol": "Espanol", "Inter Milan": "Inter", "Internazionale": "Inter",
            "AC Milan": "Milan", "Paris Saint-Germain": "Paris SG", "PSG": "Paris SG", "Olympique Marseille": "Marseille",
            "Olympique Lyonnais": "Lyon", "AS Monaco": "Monaco", "Stade Rennais": "Rennes"}


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def season_of(d):
    y = d.year if d.month >= 7 else d.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "football-research/1.0 (paper trading research)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(); status = r.status
    open(dest, "wb").write(data)
    new = not os.path.exists(SOURCES)
    with open(SOURCES, "a", newline="") as f:
        w = csv.writer(f)
        new and w.writerow(["file", "url", "downloaded_at_utc", "http_status", "sha256", "lines"])
        w.writerow([os.path.relpath(dest, HERE), url, now_utc(), status, sha256(dest), data.count(b"\n")])
    return dest


def data_paths(div, cur, refresh):
    """{season: path} for dcwf.SEASONS up to `cur`; downloads what's missing; refreshes current season."""
    paths, prov = {}, []
    for s in dcwf.SEASONS:
        if s > cur:
            break
        if s == cur:
            if refresh:
                p = download(URL.format(season=s, div=div), os.path.join(LIVE, f"{div}_{s}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.csv"))
            else:
                c = sorted(f for f in os.listdir(LIVE) if f.startswith(f"{div}_{s}_")) if os.path.isdir(LIVE) else []
                p = os.path.join(LIVE, c[-1]) if c else (os.path.join(RAW, f"E0_{s}.csv") if div == "E0" else None)
                if not p:
                    p = download(URL.format(season=s, div=div), os.path.join(LIVE, f"{div}_{s}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.csv"))
        elif div == "E0":
            p = os.path.join(RAW, f"E0_{s}.csv")
        else:
            p = os.path.join(LIVE, "hist", f"{div}_{s}.csv")
            if not os.path.exists(p):
                download(URL.format(season=s, div=div), p)
        paths[s] = p
        prov.append({"season": s, "file": os.path.relpath(p, HERE), "sha256": sha256(p), "mtime_utc":
                     dt.datetime.fromtimestamp(os.path.getmtime(p), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    if cur not in paths:
        raise SystemExit(f"season {cur} not in dcwf.SEASONS - extend the season list first")
    return paths, prov


def fit_v01(df, cur, ref):
    allm = df[df.season >= "2223"].copy()
    train = allm[allm.season >= V01["first_season"]]
    prev = {s: dcwf.PREV[s] for s in dcwf.SEASONS if s in dcwf.PREV and s >= "2324"}
    pairs = [(s, prev[s]) for s in prev if s < cur]
    pa, pdn, nt = dc_model.estimate_promoted_prior(allm, pairs)
    pri = {t: (pa, pdn) for t in dc_model.promoted_teams(allm, cur, dcwf.PREV[cur])}
    m = dc_model.DixonColes(V01["xi"], V01["lam"], V01["alpha"], pri).fit(train, ref)
    meta = dict(model="DS:v0.1", internal="dc-xgblend-1.0.0", hyper=V01, home_adv_mult=float(np.exp(m.h)), rho=float(m.rho),
                n_train=m.n_train, converged=m.converged, promoted=sorted(pri))
    return m, meta, set(train.HomeTeam) | set(train.AwayTeam) | set(pri)


def fit_v02(df, cur, ref):
    pri = dcwf.promoted_prior(df, cur)
    m = dcwf.DC(np.log(2) / V02["hl"], V02["lam"], V02["alpha"], pri, V02["ha"], 0.0, V02["rho"]).fit(df, ref)
    meta = dict(model="DS:v0.2-wf", config="hl180_hafixed_rhofitted_lam3.0_a0.5", hyper=V02, home_adv_mult=float(np.exp(m.h)),
                rho=float(m.rho), n_train=m.n_train, converged=m.converged, promoted=sorted(pri))
    known = set(df[(df.Date < ref) & (df.Date >= ref - pd.Timedelta(days=m.lookback))].HomeTeam) | set(pri)
    return m, meta, known


def fixtures_for(date, db, fixtures_csv, leagues):
    out = []
    if fixtures_csv:
        for r in csv.DictReader(open(fixtures_csv)):
            if r.get("date", date) != date:
                continue
            out.append(dict(code=r.get("competition") or "PL", home=r["home"], away=r["away"],
                            fixture_id=int(r["fixture_id"]) if r.get("fixture_id") else None, kickoff_utc=r.get("kickoff_utc")))
    elif os.path.exists(db):
        con = sqlite3.connect(db); con.row_factory = sqlite3.Row
        q = """SELECT f.id, f.kickoff_utc, c.name comp, c.code, h.name home, a.name away FROM fixtures f
               JOIN competitions c ON c.id=f.competition_id JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id
               WHERE substr(f.kickoff_utc,1,10)=? AND f.status IN ('SCHEDULED','LIVE') ORDER BY f.kickoff_utc"""
        for r in con.execute(q, (date,)):
            code = r["code"] or COMP_TO_CODE.get(r["comp"])
            out.append(dict(code=code, home=r["home"], away=r["away"], fixture_id=r["id"], kickoff_utc=r["kickoff_utc"]))
    return [f for f in out if f["code"] in leagues]


def fd_name(n, known):
    if n in known:
        return n
    m = NAME_MAP.get(n)
    if m and m in known:
        return m
    raise SystemExit(f"team {n!r} not found in the league's training data; add it to NAME_MAP (known: {sorted(known)})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("date", help="UTC date YYYY-MM-DD"); ap.add_argument("--leagues", default=",".join(LEAGUES))
    ap.add_argument("--fixtures"); ap.add_argument("--db", default=os.path.join(HERE, "football.db"))
    ap.add_argument("--no-refresh", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.date); ref = pd.Timestamp(day); cur = season_of(day)
    leagues = [l.strip() for l in a.leagues.split(",") if l.strip()]
    bad = [l for l in leagues if l not in LEAGUES]
    if bad:
        raise SystemExit(f"unknown league code(s) {bad}; choose from {list(LEAGUES)}")
    fx = fixtures_for(a.date, a.db, a.fixtures, leagues)
    out_dir = a.out or os.path.join(HERE, "lines", a.date)
    result = dict(generated_at=now_utc(), date=a.date, fit_ref=str(ref.date()), season=cur,
                  method="fair line = quarter line where home commission-free expected return at evens is closest to 0 (ahline.fair_line)",
                  leagues={}, fixtures=[])
    if not fx:
        print(f"no fixtures for {a.date} in {leagues}"); return 0
    for code in sorted({f["code"] for f in fx}):
        div = LEAGUES[code][0]
        paths, prov = data_paths(div, cur, not a.no_refresh)
        df = dcwf.load_all(paths)
        last = df[df.Date < ref].Date.max()
        m1, meta1, known1 = fit_v01(df, cur, ref)
        m2, meta2, known2 = fit_v02(df, cur, ref)
        result["leagues"][code] = dict(div=div, competition=LEAGUES[code][1], data=prov, last_match_in_data=str(last.date()),
                                       models=[meta1, meta2])
        for f in [f for f in fx if f["code"] == code]:
            for m, meta, known in ((m1, meta1, known1), (m2, meta2, known2)):
                H, A = fd_name(f["home"], known), fd_name(f["away"], known)
                lh, la = (float(x) for x in m.lambdas(H, A))
                M = ahline.dc_matrix(lh, la, meta["rho"])
                fl = ahline.fair_line(M)
                ladder = {ahline.fmt_line(l): round(ahline.cover_prob(M, l), 4) for l in [x / 4 for x in range(-12, 13)]}
                result["fixtures"].append(dict(competition=code, fixture_id=f["fixture_id"], kickoff_utc=f["kickoff_utc"],
                    home=f["home"], away=f["away"], fd_home=H, fd_away=A, model=meta["model"], lambda_home=lh, lambda_away=la,
                    rho=meta["rho"], fair_line=fl["line"], fair_home_price=fl["home_price"], ev_at_evens=fl["ev_at_evens"],
                    home_cover_prob_by_line=ladder))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(result, open(os.path.join(out_dir, "model_lines.json"), "w"), indent=1, default=float)
    cols = ["competition", "fixture_id", "kickoff_utc", "home", "away", "model", "lambda_home", "lambda_away", "rho", "fair_line", "fair_home_price"]
    with open(os.path.join(out_dir, "model_lines.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(result["fixtures"])
    for r in result["fixtures"]:
        print(f"{r['competition']:7} {str(r['fixture_id'] or '-'):>4} {r['home']} v {r['away']:22} {r['model']:11} "
              f"lh={r['lambda_home']:.3f} la={r['lambda_away']:.3f} fair line {ahline.fmt_line(r['fair_line']):>6} @ {r['fair_home_price']:.3f}")
    for code, L in result["leagues"].items():
        print(f"[{code}] data to {L['last_match_in_data']}; current file {L['data'][-1]['file']} sha256 {L['data'][-1]['sha256'][:12]}")
    print(f"saved {out_dir}/model_lines.json|csv")
    print("log with: fsys.py add-ah-line --fixture N --model DS:v0.2-wf --snapshot morning --lh .. --la .. --rho .. "
          "--bf-line L --bf-back-home B --bf-lay-home Y --bf-liquidity Q --captured-at T --source S")
    return 0


if __name__ == "__main__":
    sys.exit(main())
