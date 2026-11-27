"""Round 1 loader (NFO v CHE, 2026-11-27). Kept for audit reproducibility."""
import csv, re, sys
sys.path.insert(0, "/workspace/football-system"); import fsys
SRC = "/workspace/odds/fixtures/EPL-2026-11-27-NFO-CHE/pre_1849.csv"
con = fsys.connect(); FID = 1
SEL = {"Home": "HOME", "Draw": "DRAW", "Away": "AWAY", "Over": "OVER", "Under": "UNDER", "Yes": "YES", "No": "NO"}
ids = {}
for r in csv.DictReader(open(SRC)):
    if r["side"] != "back" or r["market"] not in ("1X2", "OU", "BTTS", "AH"):
        continue
    line = float(r["line"]) if r["line"] else None
    if r["market"] == "AH" and not (r["bookmaker"] == "Betfair Exchange" and -1 <= line <= 1):
        continue
    if r["market"] == "AH" and line == 0: line = 0.0
    mkt = re.search(r"mkt (\S+)", r["notes"])
    if r["bookmaker"] == "Betfair Exchange":
        src = f"Betfair Exchange read-only API (delayed feed), back pre-commission, mkt {mkt.group(1) if mkt else '?'}; pre_1849.csv"
    else:
        src = f"{r['source_url'][:120]}; pre_1849.csv"
    oid = fsys.add_odds(con, FID, r["market"], SEL[r["selection"]], line, r["bookmaker"], float(r["decimal_odds"]),
                        r["captured_at_utc"], False, src, "odds_collector")
    ids[(r["market"], SEL[r["selection"]], line, r["bookmaker"])] = oid
print("odds rows:", len(ids), "ids", min(ids.values()), "-", max(ids.values()))
print("AH HOME -0.25 Betfair id:", ids[("AH", "HOME", -0.25, "Betfair Exchange")])
