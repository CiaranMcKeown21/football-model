#!/usr/bin/env python3
"""fsys - football research & PAPER-trading system (SQLite backbone + CLI + metrics).

PAPER TRADING ONLY. No real bets are placed by this tool.
SQLite is the append-only audit backbone and metrics engine; every table maps 1:1
to a Google Sheets tab via `fsys.py export` (CSV under sheets-export/).
"""
import argparse, csv, datetime as dt, json, math, os, sqlite3, sys
from collections import defaultdict
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ahline

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.environ.get("FSYS_DB", os.path.join(HERE, "football.db"))
EXPORT_DIR = os.path.join(HERE, "sheets-export")

MARKETS = {"1X2": ("HOME", "DRAW", "AWAY"), "OU": ("OVER", "UNDER"),
           "BTTS": ("YES", "NO"), "AH": ("HOME", "AWAY")}
LINE_MARKETS = {"OU", "AH"}
FIXTURE_STATUSES = ("SCHEDULED", "LIVE", "FT", "POSTPONED", "CANCELLED", "ABANDONED")
ROLES = ("statistician", "odds_collector", "match_intelligence", "strategist", "manager")
DEFAULT_COMPETITIONS = [("Premier League", "England"), ("FA Cup", "England"),
                        ("Champions League", "Europe"), ("Europa League", "Europe"),
                        ("La Liga", "Spain"), ("Serie A", "Italy"), ("Ligue 1", "France")]
COMPETITION_CODES = {"Premier League": "PL", "FA Cup": "FACup", "Champions League": "UCL", "Europa League": "UEL",
                     "La Liga": "LaLiga", "Serie A": "SerieA", "Ligue 1": "Ligue1"}
MIN_N = 100          # below this a sample is flagged SMALL
VERY_SMALL_N = 30
TS = "strftime('%Y-%m-%dT%H:%M:%SZ','now')"
TS_MS = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"

SEL_CHECK = """CHECK (
  (market='1X2'  AND selection IN ('HOME','DRAW','AWAY') AND line IS NULL) OR
  (market='BTTS' AND selection IN ('YES','NO') AND line IS NULL) OR
  (market='OU'   AND selection IN ('OVER','UNDER') AND line IS NOT NULL AND line>0 AND line*4=CAST(line*4 AS INTEGER)) OR
  (market='AH'   AND selection IN ('HOME','AWAY') AND line IS NOT NULL AND line*4=CAST(line*4 AS INTEGER)))"""

SCHEMA = f"""
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS _context (k TEXT PRIMARY KEY, v TEXT);   -- per-transaction actor for audit triggers

CREATE TABLE IF NOT EXISTS competitions (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, country TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}));

CREATE TABLE IF NOT EXISTS teams (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, country TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}));

CREATE TABLE IF NOT EXISTS fixtures (
  id INTEGER PRIMARY KEY,
  competition_id INTEGER NOT NULL REFERENCES competitions(id),
  season TEXT, stage TEXT,
  home_team_id INTEGER NOT NULL REFERENCES teams(id),
  away_team_id INTEGER NOT NULL REFERENCES teams(id),
  kickoff_utc TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'SCHEDULED' CHECK (status IN {FIXTURE_STATUSES}),
  external_ref TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}),
  CHECK (home_team_id <> away_team_id),
  UNIQUE (competition_id, home_team_id, away_team_id, kickoff_utc));

CREATE TABLE IF NOT EXISTS model_versions (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL, description TEXT,
  params TEXT NOT NULL DEFAULT '{{}}' CHECK (json_valid(params)),
  trained_until TEXT,                         -- data cut-off; later fixtures are out-of-sample
  status TEXT NOT NULL DEFAULT 'candidate' CHECK (status IN ('active','candidate','retired')),
  created_at TEXT NOT NULL DEFAULT ({TS}),
  UNIQUE (name, version));

CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY,
  fixture_id INTEGER NOT NULL REFERENCES fixtures(id),
  market TEXT NOT NULL, selection TEXT NOT NULL, line REAL,
  probability REAL NOT NULL CHECK (probability >= 0 AND probability <= 1),
  model_version_id INTEGER NOT NULL REFERENCES model_versions(id),
  agent TEXT NOT NULL DEFAULT 'statistician', notes TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}),
  {SEL_CHECK});

CREATE TABLE IF NOT EXISTS odds (                 -- odds snapshots
  id INTEGER PRIMARY KEY,
  fixture_id INTEGER NOT NULL REFERENCES fixtures(id),
  market TEXT NOT NULL, selection TEXT NOT NULL, line REAL,
  bookmaker TEXT NOT NULL,
  decimal_odds REAL NOT NULL CHECK (decimal_odds > 1),
  captured_at TEXT NOT NULL DEFAULT ({TS}),
  is_closing INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0,1)),
  source TEXT, agent TEXT NOT NULL DEFAULT 'odds_collector',
  {SEL_CHECK});

CREATE TABLE IF NOT EXISTS reports (              -- research reports
  id INTEGER PRIMARY KEY,
  agent_role TEXT NOT NULL CHECK (agent_role IN {ROLES}),
  fixture_id INTEGER REFERENCES fixtures(id),      -- NULL = general report
  title TEXT, content TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT ({TS}));

CREATE TABLE IF NOT EXISTS recommendations (
  id INTEGER PRIMARY KEY,
  fixture_id INTEGER NOT NULL REFERENCES fixtures(id),
  market TEXT NOT NULL, selection TEXT NOT NULL, line REAL,
  bookmaker TEXT NOT NULL,
  odds_taken REAL NOT NULL CHECK (odds_taken > 1),
  stake_units REAL NOT NULL CHECK (stake_units > 0),
  commission REAL NOT NULL DEFAULT 0 CHECK (commission >= 0 AND commission < 1),  -- exchange commission on net winnings
  model_prob REAL NOT NULL CHECK (model_prob >= 0 AND model_prob <= 1),
  implied_prob REAL NOT NULL,                      -- 1/odds_taken
  edge REAL NOT NULL,                              -- model_prob - implied_prob
  expected_value REAL NOT NULL,                    -- model_prob*(1+(odds_taken-1)*(1-commission)) - 1
  model_version_id INTEGER REFERENCES model_versions(id),
  prediction_id INTEGER REFERENCES predictions(id),
  odds_id INTEGER REFERENCES odds(id),
  rationale TEXT, proposed_by TEXT NOT NULL DEFAULT 'strategist',
  status TEXT NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed','approved','rejected','withdrawn')),
  manager_notes TEXT, decided_at TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}),
  withdrawn_at TEXT,
  {SEL_CHECK});

CREATE TABLE IF NOT EXISTS results (
  fixture_id INTEGER PRIMARY KEY REFERENCES fixtures(id),
  home_goals INTEGER NOT NULL CHECK (home_goals >= 0),
  away_goals INTEGER NOT NULL CHECK (away_goals >= 0),
  source TEXT,
  settled_at TEXT NOT NULL DEFAULT ({TS}));

CREATE TABLE IF NOT EXISTS paper_trades (
  id INTEGER PRIMARY KEY,
  recommendation_id INTEGER NOT NULL UNIQUE REFERENCES recommendations(id),
  stake REAL NOT NULL, odds REAL NOT NULL,
  placed_at TEXT NOT NULL DEFAULT ({TS}),
  outcome TEXT NOT NULL DEFAULT 'OPEN' CHECK (outcome IN ('OPEN','WIN','HALF_WIN','PUSH','HALF_LOSS','LOSS','VOID')),
  pnl REAL, settled_at TEXT,
  commission REAL NOT NULL DEFAULT 0,
  is_shadow INTEGER NOT NULL DEFAULT 0,   -- 1 = withdrawn pre-kickoff: still settled for 'would-have' tracking, excluded from ROI
  shadow_reason TEXT);

CREATE TABLE IF NOT EXISTS experiments (           -- commissioned investigations / model change trials
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, hypothesis TEXT,
  assigned_agent TEXT,
  baseline_model_version_id INTEGER REFERENCES model_versions(id),
  candidate_model_version_id INTEGER REFERENCES model_versions(id),
  oos_start TEXT,                                 -- out-of-sample evaluation starts (kickoff >=)
  status TEXT NOT NULL DEFAULT 'investigating' CHECK (status IN ('investigating','paused','accepted','rejected')),
  conclusion TEXT,
  created_at TEXT NOT NULL DEFAULT ({TS}), updated_at TEXT);

CREATE TABLE IF NOT EXISTS metrics (               -- saved metric snapshots (Sheets 'metrics' tab)
  id INTEGER PRIMARY KEY, computed_at TEXT NOT NULL, period_from TEXT, period_to TEXT,
  scope TEXT NOT NULL,          -- predictions | trades
  dimension TEXT NOT NULL,      -- overall | competition | market | team | bookmaker | model | week | month
  segment TEXT NOT NULL, n INTEGER NOT NULL,
  accuracy REAL, brier REAL, log_loss REAL, market_brier REAL, brier_skill REAL,
  staked REAL, pnl REAL, yield REAL, roi REAL, clv_pct REAL, beat_close_rate REAL,
  sample_flag TEXT);

CREATE TABLE IF NOT EXISTS ah_lines (              -- model fair AH line vs Betfair Exchange main AH line (one snapshot per row; immutable)
  id INTEGER PRIMARY KEY,
  fixture_id INTEGER NOT NULL REFERENCES fixtures(id),
  model_version_id INTEGER NOT NULL REFERENCES model_versions(id),
  snapshot TEXT NOT NULL CHECK (snapshot IN ('morning','close')),
  model_lambda_home REAL, model_lambda_away REAL, model_rho REAL,   -- inputs, when computed from the goal model
  model_line REAL NOT NULL CHECK (model_line*4 = CAST(model_line*4 AS INTEGER)),   -- home perspective, quarter steps
  model_home_price REAL CHECK (model_home_price IS NULL OR model_home_price > 1),  -- fair home price on model_line
  model_cover_prob_at_bf REAL CHECK (model_cover_prob_at_bf IS NULL OR (model_cover_prob_at_bf >= 0 AND model_cover_prob_at_bf <= 1)),
  bf_line REAL NOT NULL CHECK (bf_line*4 = CAST(bf_line*4 AS INTEGER)),           -- Betfair main line (nearest evens), home perspective
  bf_back_home REAL CHECK (bf_back_home IS NULL OR bf_back_home > 1),
  bf_lay_home REAL CHECK (bf_lay_home IS NULL OR bf_lay_home > 1),
  bf_back_away REAL CHECK (bf_back_away IS NULL OR bf_back_away > 1),
  bf_lay_away REAL CHECK (bf_lay_away IS NULL OR bf_lay_away > 1),
  bf_liquidity_gbp REAL,            -- GBP available at best home back price
  bf_lay_liquidity_gbp REAL,        -- GBP available at best home lay price
  bf_implied_prob REAL,             -- Betfair home-cover implied prob at bf_line
  bf_prob_method TEXT,
  gap_goals REAL NOT NULL,          -- model_line - bf_line (negative = model rates HOME stronger than Betfair)
  gap_prob REAL,                    -- model_cover_prob_at_bf - bf_implied_prob
  specialist_confidence TEXT,       -- e.g. low / med / high or 0-100, as given by the specialist
  stake_gbp REAL CHECK (stake_gbp IS NULL OR stake_gbp >= 0),     -- PAPER stake suggestion only
  stake_selection TEXT CHECK (stake_selection IS NULL OR stake_selection IN ('HOME','AWAY','NONE')),
  stake_odds REAL CHECK (stake_odds IS NULL OR stake_odds > 1),
  stake_ev_pct REAL, stake_ev_gbp REAL,
  commission REAL NOT NULL DEFAULT 0.05,
  captured_at_utc TEXT NOT NULL,    -- Betfair price capture time
  source TEXT NOT NULL,
  odds_id INTEGER REFERENCES odds(id),
  notes TEXT, agent TEXT NOT NULL DEFAULT 'manager',
  created_at TEXT NOT NULL DEFAULT ({TS}),
  UNIQUE (fixture_id, model_version_id, snapshot, captured_at_utc));

CREATE TABLE IF NOT EXISTS context_notes (         -- team news / context (Sheets 'Context' tab; immutable)
  id INTEGER PRIMARY KEY,
  fixture_id INTEGER REFERENCES fixtures(id),
  team TEXT, category TEXT NOT NULL,              -- injury | suspension | lineup | manager | motivation | weather | other ...
  note TEXT NOT NULL,
  confirmed_or_speculative TEXT NOT NULL CHECK (confirmed_or_speculative IN ('confirmed','speculative')),
  expected_line_impact TEXT,                      -- e.g. '+0.25 to away' (estimate, say so)
  source TEXT NOT NULL,
  captured_at_utc TEXT NOT NULL,
  agent TEXT NOT NULL DEFAULT 'match_intelligence',
  created_at TEXT NOT NULL DEFAULT ({TS}));

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, actor TEXT NOT NULL,
  entity TEXT NOT NULL, entity_id INTEGER, action TEXT NOT NULL CHECK (action IN ('INSERT','UPDATE','DELETE')),
  before_json TEXT, after_json TEXT);

CREATE INDEX IF NOT EXISTS ix_pred_fix ON predictions(fixture_id, market, selection, model_version_id);
CREATE INDEX IF NOT EXISTS ix_odds_fix ON odds(fixture_id, market, selection, bookmaker);
CREATE INDEX IF NOT EXISTS ix_rec_fix ON recommendations(fixture_id);
CREATE INDEX IF NOT EXISTS ix_audit_entity ON audit_log(entity, entity_id);
CREATE INDEX IF NOT EXISTS ix_ah_fix ON ah_lines(fixture_id, model_version_id, snapshot);
CREATE INDEX IF NOT EXISTS ix_ctx_fix ON context_notes(fixture_id);

-- audit_log is append-only
CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;

-- immutability rules (permanent record)
CREATE TRIGGER IF NOT EXISTS trg_predictions_immutable BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are immutable; insert a new prediction instead'); END;
CREATE TRIGGER IF NOT EXISTS trg_odds_immutable BEFORE UPDATE ON odds
WHEN NEW.fixture_id IS NOT OLD.fixture_id OR NEW.market IS NOT OLD.market OR NEW.selection IS NOT OLD.selection
  OR NEW.line IS NOT OLD.line OR NEW.bookmaker IS NOT OLD.bookmaker OR NEW.decimal_odds IS NOT OLD.decimal_odds
  OR NEW.captured_at IS NOT OLD.captured_at
BEGIN SELECT RAISE(ABORT, 'odds snapshots are immutable (only is_closing may change)'); END;
CREATE TRIGGER IF NOT EXISTS trg_rec_core_immutable BEFORE UPDATE ON recommendations
WHEN NEW.fixture_id IS NOT OLD.fixture_id OR NEW.market IS NOT OLD.market OR NEW.selection IS NOT OLD.selection
  OR NEW.line IS NOT OLD.line OR NEW.bookmaker IS NOT OLD.bookmaker OR NEW.odds_taken IS NOT OLD.odds_taken
  OR NEW.stake_units IS NOT OLD.stake_units OR NEW.model_prob IS NOT OLD.model_prob OR NEW.created_at IS NOT OLD.created_at
BEGIN SELECT RAISE(ABORT, 'recommendation core fields are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_rec_decision_final BEFORE UPDATE OF status ON recommendations
WHEN OLD.status <> 'proposed' AND NEW.status <> OLD.status AND NOT (OLD.status = 'approved' AND NEW.status = 'withdrawn')
BEGIN SELECT RAISE(ABORT, 'recommendation decision is final'); END;
CREATE TRIGGER IF NOT EXISTS trg_trade_core_immutable BEFORE UPDATE ON paper_trades
WHEN NEW.recommendation_id IS NOT OLD.recommendation_id OR NEW.stake IS NOT OLD.stake OR NEW.odds IS NOT OLD.odds
  OR NEW.placed_at IS NOT OLD.placed_at
BEGIN SELECT RAISE(ABORT, 'paper trade stake/odds are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_model_params_immutable BEFORE UPDATE ON model_versions
WHEN NEW.params IS NOT OLD.params OR NEW.name IS NOT OLD.name OR NEW.version IS NOT OLD.version
  OR NEW.trained_until IS NOT OLD.trained_until
BEGIN SELECT RAISE(ABORT, 'model versions are immutable; create a new version'); END;
CREATE TRIGGER IF NOT EXISTS trg_ah_lines_immutable BEFORE UPDATE ON ah_lines
BEGIN SELECT RAISE(ABORT, 'ah_lines rows are immutable; insert a new snapshot instead'); END;
CREATE TRIGGER IF NOT EXISTS trg_context_notes_immutable BEFORE UPDATE ON context_notes
BEGIN SELECT RAISE(ABORT, 'context notes are immutable; add a new note instead'); END;
"""

AUDITED = ["competitions", "teams", "fixtures", "model_versions", "predictions", "odds", "reports",
           "recommendations", "results", "paper_trades", "experiments", "metrics", "ah_lines", "context_notes"]
NO_DELETE = AUDITED  # permanent record: no deletes anywhere (use statuses instead)

# Sheets views: one per tab, human-readable (names instead of ids). tab -> SQL
SHEET_VIEWS = {
 "fixtures": """SELECT f.id, c.name AS competition, f.season, f.stage, h.name AS home_team, a.name AS away_team,
   f.kickoff_utc, f.status, f.external_ref, f.created_at FROM fixtures f JOIN competitions c ON c.id=f.competition_id
   JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id ORDER BY f.id""",
 "predictions": """SELECT p.id, p.fixture_id, h.name||' v '||a.name AS fixture, p.market, p.selection, p.line,
   p.probability, mv.name||':'||mv.version AS model_version, p.model_version_id, p.agent, p.notes, p.created_at
   FROM predictions p JOIN fixtures f ON f.id=p.fixture_id JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id
   JOIN model_versions mv ON mv.id=p.model_version_id ORDER BY p.id""",
 "odds": """SELECT o.id, o.fixture_id, h.name||' v '||a.name AS fixture, o.market, o.selection, o.line, o.bookmaker,
   o.decimal_odds, o.captured_at, o.is_closing, o.source, o.agent FROM odds o JOIN fixtures f ON f.id=o.fixture_id
   JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id ORDER BY o.id""",
 "reports": """SELECT r.id, r.agent_role, r.fixture_id, r.title, r.content, r.created_at FROM reports r ORDER BY r.id""",
 "recommendations": """SELECT r.id, r.fixture_id, h.name||' v '||a.name AS fixture, r.market, r.selection, r.line, r.bookmaker,
   r.odds_taken, r.stake_units, r.commission, r.model_prob, r.implied_prob, r.edge, r.expected_value, r.model_version_id, r.prediction_id,
   r.odds_id, r.rationale, r.proposed_by, r.status, r.manager_notes, r.decided_at, r.withdrawn_at, r.created_at
   FROM recommendations r JOIN fixtures f ON f.id=r.fixture_id JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id ORDER BY r.id""",
 "results": """SELECT r.fixture_id, h.name||' v '||a.name AS fixture, r.home_goals, r.away_goals, r.source, r.settled_at
   FROM results r JOIN fixtures f ON f.id=r.fixture_id JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id ORDER BY r.fixture_id""",
 "paper_trades": """SELECT t.id, t.recommendation_id, r.fixture_id, r.market, r.selection, r.line, r.bookmaker, t.stake, t.odds, t.commission,
   t.placed_at, t.outcome, t.pnl, t.settled_at, t.is_shadow, t.shadow_reason FROM paper_trades t JOIN recommendations r ON r.id=t.recommendation_id ORDER BY t.id""",
 "model_versions": "SELECT * FROM model_versions ORDER BY id",
 "experiments": "SELECT * FROM experiments ORDER BY id",
 "audit_log": "SELECT * FROM audit_log ORDER BY id",
 "metrics": "SELECT * FROM metrics ORDER BY id",
 "competitions": "SELECT * FROM competitions ORDER BY id",
 "teams": "SELECT * FROM teams ORDER BY id",
 "ah_lines_raw": "SELECT * FROM ah_lines ORDER BY id",
 "context": """SELECT id AS note_id, fixture_id, team, category, note, confirmed_or_speculative, expected_line_impact,
   source, captured_at_utc FROM context_notes ORDER BY id""",
}
# Python-built tabs (derived columns, e.g. AH outcomes from results). file stem -> Sheets tab name
DERIVED_TABS = {"ah_lines": "AH Lines"}
TAB_NAMES = {"context": "Context", "ah_lines_raw": "ah_lines_raw"}

# ----------------------------------------------------------------------------- db

def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def utc(s):
    """Normalise a timestamp to 'YYYY-MM-DDTHH:MM:SSZ' (naive input assumed UTC)."""
    if s is None:
        return None
    s = s.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10:
        s += "T00:00:00"
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def connect(db=DEFAULT_DB):
    con = sqlite3.connect(db, isolation_level=None, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con

@contextmanager
def tx(con, actor="manager"):
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("INSERT OR REPLACE INTO _context(k,v) VALUES('actor',?)", (actor,))
        yield con
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise

def _audit_trigger_sql(con):
    out = []
    actor = "COALESCE((SELECT v FROM _context WHERE k='actor'),'unknown')"
    for t in AUDITED:
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        jo = lambda p: "json_object(" + ",".join(f"'{c}',{p}.{c}" for c in cols) + ")"
        for action in ("INSERT", "UPDATE", "DELETE"):
            before = "NULL" if action == "INSERT" else jo("OLD")
            after = "NULL" if action == "DELETE" else jo("NEW")
            rid = "OLD.rowid" if action == "DELETE" else "NEW.rowid"
            out.append(f"CREATE TRIGGER IF NOT EXISTS trg_audit_{t}_{action.lower()} AFTER {action} ON {t} BEGIN "
                       f"INSERT INTO audit_log(ts,actor,entity,entity_id,action,before_json,after_json) "
                       f"VALUES ({TS_MS},{actor},'{t}',{rid},'{action}',{before},{after}); END;")
        if t in NO_DELETE:
            out.append(f"CREATE TRIGGER IF NOT EXISTS trg_{t}_no_delete BEFORE DELETE ON {t} BEGIN "
                       f"SELECT RAISE(ABORT, '{t} is a permanent record; deletes are not allowed'); END;")
    return "\n".join(out)

MIGRATIONS = [("recommendations", "commission", "REAL NOT NULL DEFAULT 0 CHECK (commission >= 0 AND commission < 1)"),
              ("paper_trades", "commission", "REAL NOT NULL DEFAULT 0"),
              ("recommendations", "withdrawn_at", "TEXT"),
              ("paper_trades", "is_shadow", "INTEGER NOT NULL DEFAULT 0"),
              ("paper_trades", "shadow_reason", "TEXT"),
              ("competitions", "code", "TEXT")]

def migrate(con):
    old = con.execute("SELECT sql FROM sqlite_master WHERE name='trg_rec_decision_final'").fetchone()
    if old and "withdrawn" not in old[0]:   # allow approved -> withdrawn (pre-kickoff withdrawal)
        con.execute("DROP TRIGGER trg_rec_decision_final")
        con.execute("INSERT INTO audit_log(ts,actor,entity,entity_id,action,before_json,after_json) VALUES "
                    f"({TS_MS},'system:migrate','schema:trg_rec_decision_final',NULL,'UPDATE',json_object('sql',?),"
                    "json_object('change','allow approved->withdrawn pre-kickoff'))", (old[0],))
    for t, col, decl in MIGRATIONS:
        if col not in [r[1] for r in con.execute(f"PRAGMA table_info({t})")]:
            con.execute(f"ALTER TABLE {t} ADD COLUMN {col} {decl}")
            for a in ("insert", "update", "delete"):   # regenerate audit triggers so new column is captured
                con.execute(f"DROP TRIGGER IF EXISTS trg_audit_{t}_{a}")
            con.execute("INSERT INTO audit_log(ts,actor,entity,entity_id,action,before_json,after_json) VALUES "
                        f"({TS_MS},'system:migrate','schema:{t}',NULL,'UPDATE',NULL,json_object('added_column',?,'decl',?))", (col, decl))

def init_db(db=DEFAULT_DB, seed_competitions=True):
    con = connect(db)
    con.executescript(SCHEMA)
    migrate(con)
    con.executescript(SCHEMA)   # recreate anything migrate dropped
    con.executescript(_audit_trigger_sql(con))
    if seed_competitions:
        with tx(con, "system:init"):
            for name, country in DEFAULT_COMPETITIONS:
                con.execute("INSERT OR IGNORE INTO competitions(name,country) VALUES(?,?)", (name, country))
                con.execute("UPDATE competitions SET code=? WHERE name=? AND code IS NULL", (COMPETITION_CODES.get(name), name))
    return con

def dump_schema(con, path):
    with open(path, "w") as f:
        f.write("-- generated by `fsys.py init`; full schema incl. generated audit triggers\n")
        for (sql,) in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type DESC, name"):
            f.write(sql + ";\n\n")

# ----------------------------------------------------------------------------- helpers

def norm_sel(market, selection, line):
    market = market.upper(); selection = selection.upper()
    if market not in MARKETS:
        raise ValueError(f"market must be one of {list(MARKETS)}")
    if selection not in MARKETS[market]:
        raise ValueError(f"selection for {market} must be one of {MARKETS[market]}")
    if market in LINE_MARKETS:
        if line is None:
            raise ValueError(f"{market} requires --line")
        line = float(line)
        if abs(line * 4 - round(line * 4)) > 1e-9:
            raise ValueError("line must be a multiple of 0.25")
    else:
        line = None
    return market, selection, line

def canon_line(market, selection, line):
    """Home-perspective line so AH HOME -1.5 and AWAY +1.5 group together."""
    if market == "AH" and selection == "AWAY":
        return -line
    return line

def get_or_create(con, table, name, **extra):
    r = con.execute(f"SELECT id FROM {table} WHERE name=?", (name,)).fetchone()
    if r:
        return r[0]
    cols = ["name"] + list(extra); vals = [name] + list(extra.values())
    return con.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES({','.join('?'*len(cols))})", vals).lastrowid

def resolve_model(con, ref):
    if ref is None:
        return None
    ref = str(ref)
    if ref.isdigit():
        r = con.execute("SELECT id FROM model_versions WHERE id=?", (int(ref),)).fetchone()
    else:
        name, _, ver = ref.partition(":")
        r = con.execute("SELECT id FROM model_versions WHERE name=? AND version=?", (name, ver)).fetchone()
    if not r:
        raise ValueError(f"unknown model version {ref!r} (use id or name:version)")
    return r[0]

def fixture_row(con, fid):
    r = con.execute("SELECT * FROM fixtures WHERE id=?", (fid,)).fetchone()
    if not r:
        raise ValueError(f"unknown fixture {fid}")
    return r

# ----------------------------------------------------------------------------- write API

def add_fixture(con, competition, home, away, kickoff, status="SCHEDULED", season=None, stage=None,
                external_ref=None, actor="manager"):
    with tx(con, actor):
        cid = get_or_create(con, "competitions", competition)
        h = get_or_create(con, "teams", home); a = get_or_create(con, "teams", away)
        return con.execute("INSERT INTO fixtures(competition_id,season,stage,home_team_id,away_team_id,kickoff_utc,status,external_ref)"
                           " VALUES(?,?,?,?,?,?,?,?)", (cid, season, stage, h, a, utc(kickoff), status.upper(), external_ref)).lastrowid

def set_fixture_status(con, fid, status, actor="manager"):
    with tx(con, actor):
        con.execute("UPDATE fixtures SET status=? WHERE id=?", (status.upper(), fid))

def add_model(con, name, version, description=None, params=None, trained_until=None, status="candidate", actor="manager", at=None):
    with tx(con, actor):
        return con.execute("INSERT INTO model_versions(name,version,description,params,trained_until,status,created_at)"
                           " VALUES(?,?,?,?,?,?,?)", (name, version, description, json.dumps(params or {}),
                                                       utc(trained_until), status, utc(at) or now_utc())).lastrowid

def set_model_status(con, mid, status, actor="manager"):
    with tx(con, actor):
        con.execute("UPDATE model_versions SET status=? WHERE id=?", (status, mid))

def add_prediction(con, fixture_id, market, selection, line, probability, model, agent="statistician", notes=None, at=None):
    market, selection, line = norm_sel(market, selection, line)
    at = utc(at) or now_utc()
    f = fixture_row(con, fixture_id)
    late = at > f["kickoff_utc"]
    with tx(con, agent):
        pid = con.execute("INSERT INTO predictions(fixture_id,market,selection,line,probability,model_version_id,agent,notes,created_at)"
                          " VALUES(?,?,?,?,?,?,?,?,?)", (fixture_id, market, selection, line, float(probability),
                                                         resolve_model(con, model), agent, notes, at)).lastrowid
    return pid, late

def add_odds(con, fixture_id, market, selection, line, bookmaker, odds, at=None, closing=False, source=None, agent="odds_collector"):
    market, selection, line = norm_sel(market, selection, line)
    with tx(con, agent):
        return con.execute("INSERT INTO odds(fixture_id,market,selection,line,bookmaker,decimal_odds,captured_at,is_closing,source,agent)"
                           " VALUES(?,?,?,?,?,?,?,?,?,?)", (fixture_id, market, selection, line, bookmaker, float(odds),
                                                           utc(at) or now_utc(), int(bool(closing)), source, agent)).lastrowid

def mark_closing(con, fixture_id, actor="odds_collector"):
    """Flag the last pre-kickoff snapshot per (market, selection, line, bookmaker) as closing."""
    f = fixture_row(con, fixture_id)
    rows = con.execute("SELECT * FROM odds WHERE fixture_id=? ORDER BY captured_at, id", (fixture_id,)).fetchall()
    latest = {}
    for r in rows:
        if r["captured_at"] <= f["kickoff_utc"]:
            latest[(r["market"], r["selection"], r["line"], r["bookmaker"])] = r["id"]
    closing_ids = set(latest.values()); n = 0
    with tx(con, actor):
        for r in rows:
            want = 1 if r["id"] in closing_ids else 0
            if r["is_closing"] != want:
                con.execute("UPDATE odds SET is_closing=? WHERE id=?", (want, r["id"])); n += 1
    return len(closing_ids)

def add_report(con, role, content, fixture_id=None, title=None, at=None):
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    with tx(con, role):
        return con.execute("INSERT INTO reports(agent_role,fixture_id,title,content,created_at) VALUES(?,?,?,?,?)",
                           (role, fixture_id, title, content, utc(at) or now_utc())).lastrowid

def recommend(con, fixture_id, market, selection, line, bookmaker, odds, stake, prob=None, model=None,
              prediction_id=None, odds_id=None, rationale=None, proposed_by="strategist", at=None, force=False, commission=0.0):
    market, selection, line = norm_sel(market, selection, line)
    at = utc(at) or now_utc()
    f = fixture_row(con, fixture_id)
    if at > f["kickoff_utc"] and not force:
        raise ValueError("recommendation after kickoff (use --force to record anyway)")
    mid = resolve_model(con, model)
    if prediction_id is not None:
        p = con.execute("SELECT * FROM predictions WHERE id=?", (prediction_id,)).fetchone()
        if not p:
            raise ValueError("unknown prediction")
        prob = p["probability"] if prob is None else prob
        mid = mid or p["model_version_id"]
    if prob is None:
        raise ValueError("need --prob or --prediction-id")
    odds = float(odds); prob = float(prob); implied = 1 / odds; c = float(commission or 0)
    eff = 1 + (odds - 1) * (1 - c)
    with tx(con, proposed_by):
        return con.execute("""INSERT INTO recommendations(fixture_id,market,selection,line,bookmaker,odds_taken,stake_units,commission,
            model_prob,implied_prob,edge,expected_value,model_version_id,prediction_id,odds_id,rationale,proposed_by,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fixture_id, market, selection, line, bookmaker, odds, float(stake), c, prob, implied, prob - implied,
             prob * eff - 1, mid, prediction_id, odds_id, rationale, proposed_by, at)).lastrowid

def decide(con, rec_id, decision, notes=None, actor="manager", at=None):
    decision = decision.lower()
    if decision not in ("approved", "rejected", "withdrawn"):
        raise ValueError("decision must be approved/rejected/withdrawn")
    r = con.execute("SELECT * FROM recommendations WHERE id=?", (rec_id,)).fetchone()
    if not r:
        raise ValueError("unknown recommendation")
    if r["status"] != "proposed":
        raise ValueError(f"recommendation {rec_id} already {r['status']}")
    at = utc(at) or now_utc()
    with tx(con, actor):
        con.execute("UPDATE recommendations SET status=?, manager_notes=?, decided_at=? WHERE id=?", (decision, notes, at, rec_id))
        if decision == "approved":
            return con.execute("INSERT INTO paper_trades(recommendation_id,stake,odds,placed_at,commission) VALUES(?,?,?,?,?)",
                               (rec_id, r["stake_units"], r["odds_taken"], at, r["commission"])).lastrowid
    return None

def withdraw_approved(con, rec_id, notes, actor="manager", at=None, force=False):
    """Pre-kickoff withdrawal of an APPROVED recommendation. Original rows are kept; the paper trade becomes a
    shadow trade (still settled to show what it would have returned, excluded from ROI/yield)."""
    r = con.execute("SELECT * FROM recommendations WHERE id=?", (rec_id,)).fetchone()
    if not r or r["status"] != "approved":
        raise ValueError("only an approved recommendation can be withdrawn this way")
    at = utc(at) or now_utc()
    if at >= fixture_row(con, r["fixture_id"])["kickoff_utc"] and not force:
        raise ValueError("withdrawal must be before kickoff (use --force)")
    with tx(con, actor):
        con.execute("UPDATE recommendations SET status='withdrawn', withdrawn_at=?, manager_notes=COALESCE(manager_notes||' | ','')||? WHERE id=?",
                    (at, "WITHDRAWN: " + (notes or ""), rec_id))
        con.execute("UPDATE paper_trades SET is_shadow=1, shadow_reason=? WHERE recommendation_id=?", (notes, rec_id))
    return con.execute("SELECT id FROM paper_trades WHERE recommendation_id=?", (rec_id,)).fetchone()[0]

def add_result(con, fixture_id, home_goals, away_goals, source=None, at=None, actor="manager"):
    fixture_row(con, fixture_id)
    with tx(con, actor):
        con.execute("""INSERT INTO results(fixture_id,home_goals,away_goals,source,settled_at) VALUES(?,?,?,?,?)
                       ON CONFLICT(fixture_id) DO UPDATE SET home_goals=excluded.home_goals, away_goals=excluded.away_goals,
                       source=excluded.source, settled_at=excluded.settled_at""",
                    (fixture_id, int(home_goals), int(away_goals), source, utc(at) or now_utc()))
        con.execute("UPDATE fixtures SET status='FT' WHERE id=? AND status<>'FT'", (fixture_id,))

def settle_outcome(market, selection, line, hg, ag):
    """Outcome of a selection: WIN / HALF_WIN / PUSH / HALF_LOSS / LOSS. Quarter lines split stake in two."""
    if market == "1X2":
        res = "HOME" if hg > ag else "AWAY" if ag > hg else "DRAW"
        return "WIN" if selection == res else "LOSS"
    if market == "BTTS":
        return "WIN" if (selection == "YES") == (hg > 0 and ag > 0) else "LOSS"
    if market not in ("OU", "AH"):
        raise ValueError(market)
    q = line * 4
    lines = [line] if abs(q - round(q)) < 1e-9 and round(q) % 2 == 0 else [line - 0.25, line + 0.25]
    parts = []
    for l in lines:
        if market == "OU":
            m = (hg + ag) - l if selection == "OVER" else l - (hg + ag)
        else:
            m = (hg - ag if selection == "HOME" else ag - hg) + l
        parts.append(1 if m > 1e-9 else -1 if m < -1e-9 else 0)
    if len(parts) == 1:
        return {1: "WIN", 0: "PUSH", -1: "LOSS"}[parts[0]]
    s = sorted(parts)
    return {(1, 1): "WIN", (0, 1): "HALF_WIN", (0, 0): "PUSH", (-1, 0): "HALF_LOSS", (-1, -1): "LOSS"}[tuple(s)]

def trade_pnl(outcome, stake, odds, commission=0.0):
    g = _gross_pnl(outcome, stake, odds)
    return g * (1 - commission) if g > 0 else g

def _gross_pnl(outcome, stake, odds):
    return {"WIN": stake * (odds - 1), "HALF_WIN": stake / 2 * (odds - 1), "PUSH": 0.0, "VOID": 0.0,
            "HALF_LOSS": -stake / 2, "LOSS": -stake}[outcome]

def settle(con, at=None, actor="manager"):
    at = utc(at) or now_utc()
    rows = con.execute("""SELECT t.id, t.stake, t.odds, t.commission, r.market, r.selection, r.line, f.status, res.home_goals, res.away_goals
        FROM paper_trades t JOIN recommendations r ON r.id=t.recommendation_id JOIN fixtures f ON f.id=r.fixture_id
        LEFT JOIN results res ON res.fixture_id=f.id WHERE t.outcome='OPEN'""").fetchall()
    done = []
    with tx(con, actor):
        for r in rows:
            if r["home_goals"] is not None:
                o = settle_outcome(r["market"], r["selection"], r["line"], r["home_goals"], r["away_goals"])
            elif r["status"] in ("CANCELLED", "ABANDONED"):
                o = "VOID"
            else:
                continue
            p = round(trade_pnl(o, r["stake"], r["odds"], r["commission"]), 6)
            con.execute("UPDATE paper_trades SET outcome=?, pnl=?, settled_at=? WHERE id=?", (o, p, at, r["id"]))
            done.append((r["id"], o, p))
    return done

def add_experiment(con, name, hypothesis=None, baseline=None, candidate=None, oos_start=None, assigned_agent=None, actor="manager", at=None):
    with tx(con, actor):
        return con.execute("INSERT INTO experiments(name,hypothesis,assigned_agent,baseline_model_version_id,candidate_model_version_id,"
                           "oos_start,created_at) VALUES(?,?,?,?,?,?,?)", (name, hypothesis, assigned_agent, resolve_model(con, baseline),
                           resolve_model(con, candidate), utc(oos_start), utc(at) or now_utc())).lastrowid

def update_experiment(con, eid, status=None, conclusion=None, actor="manager"):
    with tx(con, actor):
        if status:
            con.execute("UPDATE experiments SET status=?, updated_at=? WHERE id=?", (status, now_utc(), eid))
        if conclusion:
            con.execute("UPDATE experiments SET conclusion=?, updated_at=? WHERE id=?", (conclusion, now_utc(), eid))

# ----------------------------------------------------------------------------- metrics

def iso_week(ts):
    d = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"

def sample_flag(n, min_n=MIN_N):
    if n < VERY_SMALL_N:
        return f"VERY SMALL SAMPLE (n<{VERY_SMALL_N}) - no conclusions"
    if n < min_n:
        return f"SMALL SAMPLE (n<{min_n}) - indicative only"
    return ""

def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    if n < 2:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    return m, m - 1.96 * se, m + 1.96 * se

def closing_tables(con):
    """closing odds per selection {key: {bookmaker: odds}} and de-vigged fair closing probs (avg across books)."""
    by_sel = defaultdict(dict); books = defaultdict(dict)
    for r in con.execute("SELECT * FROM odds WHERE is_closing=1"):
        by_sel[(r["fixture_id"], r["market"], r["selection"], r["line"])][r["bookmaker"]] = r["decimal_odds"]
        books[(r["fixture_id"], r["market"], canon_line(r["market"], r["selection"], r["line"]), r["bookmaker"])][r["selection"]] = r["decimal_odds"]
    fair_acc = defaultdict(list)
    for (fid, m, cl, bk), sels in books.items():
        if set(sels) == set(MARKETS[m]):
            inv = {s: 1 / o for s, o in sels.items()}; tot = sum(inv.values())
            for s, v in inv.items():
                fair_acc[(fid, m, cl, s)].append(v / tot)
    fair = {k: sum(v) / len(v) for k, v in fair_acc.items()}
    return by_sel, fair

def load_prediction_records(con, frm=None, to=None, model=None):
    """Latest pre-kickoff prediction per (fixture, market, line, selection, model) for finished fixtures."""
    q = """SELECT p.*, f.kickoff_utc, c.name AS competition, h.name AS home, a.name AS away,
             r.home_goals, r.away_goals, mv.name||':'||mv.version AS model
           FROM predictions p JOIN fixtures f ON f.id=p.fixture_id JOIN competitions c ON c.id=f.competition_id
           JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id
           JOIN results r ON r.fixture_id=f.id JOIN model_versions mv ON mv.id=p.model_version_id
           WHERE p.created_at <= f.kickoff_utc
             AND p.id = (SELECT p2.id FROM predictions p2 WHERE p2.fixture_id=p.fixture_id AND p2.market=p.market
                         AND p2.selection=p.selection AND p2.line IS p.line AND p2.model_version_id=p.model_version_id
                         AND p2.created_at <= f.kickoff_utc ORDER BY p2.created_at DESC, p2.id DESC LIMIT 1)"""
    args = []
    if frm: q += " AND f.kickoff_utc >= ?"; args.append(utc(frm))
    if to: q += " AND f.kickoff_utc < ?"; args.append(utc(to))
    if model: q += " AND p.model_version_id = ?"; args.append(resolve_model(con, model))
    _, fair = closing_tables(con)
    recs = []
    for r in con.execute(q, args):
        d = dict(r)
        d["outcome"] = settle_outcome(d["market"], d["selection"], d["line"], d["home_goals"], d["away_goals"])
        d["y"] = 1 if d["outcome"] == "WIN" else 0 if d["outcome"] == "LOSS" else None  # half/push excluded
        d["cline"] = canon_line(d["market"], d["selection"], d["line"])
        d["market_prob"] = fair.get((d["fixture_id"], d["market"], d["cline"], d["selection"]))
        recs.append(d)
    return recs

def load_trade_records(con, frm=None, to=None, shadow=False):
    q = """SELECT t.*, r.fixture_id, r.market, r.selection, r.line, r.bookmaker, r.model_prob, r.edge, r.model_version_id,
             f.kickoff_utc, c.name AS competition, h.name AS home, a.name AS away
           FROM paper_trades t JOIN recommendations r ON r.id=t.recommendation_id JOIN fixtures f ON f.id=r.fixture_id
           JOIN competitions c ON c.id=f.competition_id JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id
           WHERE t.outcome NOT IN ('OPEN','VOID') AND t.is_shadow = ?"""
    args = [1 if shadow else 0]
    if frm: q += " AND f.kickoff_utc >= ?"; args.append(utc(frm))
    if to: q += " AND f.kickoff_utc < ?"; args.append(utc(to))
    by_sel, fair = closing_tables(con)
    out = []
    for r in con.execute(q, args):
        d = dict(r)
        cl = by_sel.get((d["fixture_id"], d["market"], d["selection"], d["line"]), {})
        close = cl.get(d["bookmaker"]) or (sum(cl.values()) / len(cl) if cl else None)
        d["closing_odds"] = close
        d["clv_pct"] = d["odds"] / close - 1 if close else None
        fp = fair.get((d["fixture_id"], d["market"], canon_line(d["market"], d["selection"], d["line"]), d["selection"]))
        d["clv_fair"] = d["odds"] * fp - 1 if fp else None  # EV vs no-vig closing price
        out.append(d)
    return out

def prob_metrics(recs, min_n=MIN_N):
    b = [r for r in recs if r["y"] is not None]
    n = len(b)
    m = {"n": n, "n_fixtures": len({r["fixture_id"] for r in b}), "flag": sample_flag(n, min_n)}
    if n == 0:
        return m
    m["brier"] = sum((r["probability"] - r["y"]) ** 2 for r in b) / n
    eps = 1e-6
    m["log_loss"] = -sum(math.log(min(max(r["probability"] if r["y"] else 1 - r["probability"], eps), 1)) for r in b) / n
    mk = [r for r in b if r["market_prob"] is not None]
    if mk:
        mb = sum((r["market_prob"] - r["y"]) ** 2 for r in mk) / len(mk)
        modb = sum((r["probability"] - r["y"]) ** 2 for r in mk) / len(mk)
        m.update(market_n=len(mk), market_brier=mb, model_brier_same=modb, brier_skill=(1 - modb / mb) if mb else None)
        pf = defaultdict(list)  # paired model-minus-market Brier, clustered by fixture
        for r in mk:
            pf[r["fixture_id"]].append((r["probability"] - r["y"]) ** 2 - (r["market_prob"] - r["y"]) ** 2)
        dm, lo, hi = mean_ci([sum(v) / len(v) for v in pf.values()])
        m.update(vs_market_diff=dm, vs_market_ci=(lo, hi), vs_market_fixtures=len(pf))
    groups = defaultdict(list)
    for r in recs:
        groups[(r["fixture_id"], r["market"], r["cline"], r["model_version_id"])].append(r)
    hits = []
    for g in groups.values():
        if any(r["y"] is None for r in g):
            continue
        if len(g) == 1:
            p, y = g[0]["probability"], g[0]["y"]
            hits.append(1 if (p >= 0.5) == (y == 1) else 0)
        else:
            hits.append(max(g, key=lambda r: r["probability"])["y"])
    if hits:
        m["accuracy"] = sum(hits) / len(hits); m["accuracy_n"] = len(hits)
    return m

def calibration(recs, bins=10):
    b = [r for r in recs if r["y"] is not None]
    acc = [[0, 0.0, 0] for _ in range(bins)]
    for r in b:
        i = min(int(r["probability"] * bins), bins - 1)
        acc[i][0] += 1; acc[i][1] += r["probability"]; acc[i][2] += r["y"]
    rows = []
    for i, (n, ps, ys) in enumerate(acc):
        if n:
            rows.append({"bin": f"{i/bins:.1f}-{(i+1)/bins:.1f}", "n": n, "mean_pred": ps / n, "observed": ys / n,
                         "gap": ys / n - ps / n, "flag": sample_flag(n, 30) and "small bin"})
    return rows

def trade_metrics(trades, bankroll=100.0, min_n=MIN_N):
    n = len(trades)
    m = {"n": n, "flag": sample_flag(n, min_n)}
    if n == 0:
        return m
    st = sum(t["stake"] for t in trades); pnl = sum(t["pnl"] for t in trades)
    m.update(staked=st, pnl=pnl, yield_=pnl / st if st else None, roi=pnl / bankroll,
             win_rate=sum(1 for t in trades if t["outcome"] in ("WIN", "HALF_WIN")) / n,
             avg_odds=sum(t["odds"] for t in trades) / n)
    _, lo, hi = mean_ci([t["pnl"] / t["stake"] for t in trades])
    m["yield_ci"] = (lo, hi)
    c = [t["clv_pct"] for t in trades if t["clv_pct"] is not None]
    if c:
        mc, lo, hi = mean_ci(c)
        m.update(clv_n=len(c), clv_pct=mc, clv_ci=(lo, hi), beat_close_rate=sum(1 for x in c if x > 0) / len(c))
    cf = [t["clv_fair"] for t in trades if t["clv_fair"] is not None]
    if cf:
        m["clv_fair"] = sum(cf) / len(cf)
    return m

DIMENSIONS = {
    "competition": lambda r: [r["competition"]],
    "market": lambda r: [r["market"]],
    "team": lambda r: [r["home"], r["away"]],
    "bookmaker": lambda r: [r.get("bookmaker")] if r.get("bookmaker") else [],
    "model": lambda r: [r.get("model") or str(r.get("model_version_id"))],
    "week": lambda r: [iso_week(r["kickoff_utc"])],
    "month": lambda r: [r["kickoff_utc"][:7]],
}

def breakdown(recs, dim):
    g = defaultdict(list)
    for r in recs:
        for k in DIMENSIONS[dim](r):
            g[k].append(r)
    return dict(sorted(g.items()))

def compare_models(con, baseline, candidate, oos_start=None, oos_end=None, min_n=MIN_N):
    """Paired out-of-sample Brier comparison clustered by fixture. Negative diff = candidate better."""
    b_id, c_id = resolve_model(con, baseline), resolve_model(con, candidate)
    tu = [r[0] for r in con.execute("SELECT trained_until FROM model_versions WHERE id IN (?,?)", (b_id, c_id)) if r[0]]
    start = max([x for x in [utc(oos_start)] + tu if x] or [None]) if (oos_start or tu) else None
    base = {(r["fixture_id"], r["market"], r["cline"], r["selection"]): r for r in load_prediction_records(con, start, oos_end, b_id)}
    cand = {(r["fixture_id"], r["market"], r["cline"], r["selection"]): r for r in load_prediction_records(con, start, oos_end, c_id)}
    per_fix = defaultdict(list); ll = []
    for k in base.keys() & cand.keys():
        y = base[k]["y"]
        if y is None:
            continue
        pb, pc = base[k]["probability"], cand[k]["probability"]
        per_fix[k[0]].append((pc - y) ** 2 - (pb - y) ** 2)
        clip = lambda p: min(max(p if y else 1 - p, 1e-6), 1)
        ll.append(-math.log(clip(pc)) + math.log(clip(pb)))
    diffs = [sum(v) / len(v) for v in per_fix.values()]
    m, lo, hi = mean_ci(diffs)
    n = len(diffs)
    if n < min_n:
        verdict = f"INSUFFICIENT SAMPLE ({n} fixtures < {min_n}) - no conclusion; do not change model"
    elif hi is not None and hi < 0:
        verdict = "Candidate BETTER out-of-sample (95% CI of Brier diff excludes 0)"
    elif lo is not None and lo > 0:
        verdict = "Candidate WORSE out-of-sample (95% CI excludes 0)"
    else:
        verdict = "No measurable difference (95% CI includes 0)"
    return {"oos_start": start, "n_fixtures": n, "n_rows": sum(len(v) for v in per_fix.values()),
            "brier_diff": m, "ci": (lo, hi), "logloss_diff": (sum(ll) / len(ll)) if ll else None, "verdict": verdict}

# ----------------------------------------------------------------------------- rendering

def f3(x, pct=False):
    if x is None:
        return "-"
    return f"{x*100:+.1f}%" if pct else f"{x:.4f}"

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)

PRED_H = ["segment", "n", "acc", "brier", "logloss", "mkt brier", "skill vs mkt", "flag"]
def pred_row(seg, m):
    return [seg, m["n"], f3(m.get("accuracy"), True).lstrip("+") if m.get("accuracy") is not None else "-",
            f3(m.get("brier")), f3(m.get("log_loss")), f3(m.get("market_brier")), f3(m.get("brier_skill"), True), m["flag"]]

TRADE_H = ["segment", "n", "staked", "P&L", "yield", "yield 95% CI", "ROI", "CLV", "beat close", "flag"]
def trade_row(seg, m):
    if not m["n"]:
        return [seg, 0] + ["-"] * 7 + [m["flag"]]
    ci = m.get("yield_ci", (None, None))
    cis = f"[{f3(ci[0], True)}, {f3(ci[1], True)}]" if ci[0] is not None else "-"
    return [seg, m["n"], f"{m['staked']:.1f}", f"{m['pnl']:+.2f}", f3(m["yield_"], True), cis, f3(m["roi"], True),
            f3(m.get("clv_pct"), True), f3(m.get("beat_close_rate"), True).lstrip("+") if m.get("beat_close_rate") is not None else "-", m["flag"]]

def metrics_markdown(con, frm=None, to=None, model=None, dims=None, bankroll=100.0, min_n=MIN_N, save=False):
    dims = dims or ["competition", "market", "team", "bookmaker", "model", "week", "month"]
    preds = load_prediction_records(con, frm, to, model)
    trades = load_trade_records(con, frm, to)
    out = [f"## Metrics ({frm or 'start'} -> {to or 'now'}){' model='+model if model else ''}",
           f"_Predictions: latest pre-kickoff prediction per selection & model, finished fixtures only; half/push outcomes excluded "
           f"from probability metrics. Samples n<{min_n} are flagged. Paper trading only; ROI is vs a {bankroll:g}-unit bankroll, "
           f"yield = P&L / staked._", "", "### Prediction quality - overall"]
    pm = prob_metrics(preds, min_n); tm = trade_metrics(trades, bankroll, min_n)
    out.append(md_table(PRED_H, [pred_row("ALL", pm)]))
    out += ["", "### Paper trading - overall", md_table(TRADE_H, [trade_row("ALL", tm)])]
    if tm.get("clv_fair") is not None:
        out.append(f"\nMean EV vs no-vig closing price: {f3(tm['clv_fair'], True)} (n={len(trades)})")
    saved = []
    def keep(scope, dim, seg, m):
        saved.append((scope, dim, seg, m))
    keep("predictions", "overall", "ALL", pm); keep("trades", "overall", "ALL", tm)
    out += ["", "### Calibration (all models pooled; use --model for one)",
            md_table(["bin", "n", "mean pred", "observed", "gap", "note"],
                     [[c["bin"], c["n"], f3(c["mean_pred"]), f3(c["observed"]), f"{c['gap']:+.3f}", c["flag"]] for c in calibration(preds)])]
    for dim in dims:
        if dim != "bookmaker":
            rows = []
            for seg, rs in breakdown(preds, dim).items():
                m = prob_metrics(rs, min_n); rows.append(pred_row(seg, m)); keep("predictions", dim, seg, m)
            if rows:
                out += ["", f"### Prediction quality by {dim}", md_table(PRED_H, rows)]
        if dim != "model":
            rows = []
            for seg, rs in breakdown(trades, dim).items():
                m = trade_metrics(rs, bankroll, min_n); rows.append(trade_row(seg, m)); keep("trades", dim, seg, m)
            if rows:
                out += ["", f"### Paper trading by {dim}", md_table(TRADE_H, rows)]
    if save:
        ts = now_utc()
        with tx(con, "manager:metrics"):
            for scope, dim, seg, m in saved:
                con.execute("""INSERT INTO metrics(computed_at,period_from,period_to,scope,dimension,segment,n,accuracy,brier,log_loss,
                    market_brier,brier_skill,staked,pnl,yield,roi,clv_pct,beat_close_rate,sample_flag)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (ts, utc(frm), utc(to), scope, dim, seg, m["n"], m.get("accuracy"), m.get("brier"), m.get("log_loss"),
                     m.get("market_brier"), m.get("brier_skill"), m.get("staked"), m.get("pnl"), m.get("yield_"),
                     m.get("roi"), m.get("clv_pct"), m.get("beat_close_rate"), m["flag"]))
    return "\n".join(out)

# ----------------------------------------------------------------------------- weekly report

def classify_trades(m, min_n):
    if not m["n"]:
        return None
    ylo, yhi = m.get("yield_ci", (None, None)); clo, chi = m.get("clv_ci", (None, None))
    if m["n"] >= min_n:
        if (ylo is not None and ylo > 0) or (clo is not None and clo > 0):
            return "working"
        if (yhi is not None and yhi < 0) or (chi is not None and chi < 0):
            return "not_working"
        return "inconclusive"
    if m["yield_"] > 0 and (m.get("clv_pct") or 0) > 0:
        return "promising_small"
    if m["yield_"] < 0 and (m.get("clv_pct") or 0) < 0:
        return "concerning_small"
    return "inconclusive"

def weekly_report(con, week_ending=None, bankroll=100.0, min_n=MIN_N):
    end = dt.datetime.fromisoformat(utc(week_ending or now_utc()).replace("Z", "+00:00"))
    start = end - dt.timedelta(days=7)
    s, e = start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")
    L = [f"# Weekly management report - week ending {e}", "",
         f"Period: {s} -> {e} (UTC). Generated {now_utc()}. **Paper trading only - no real money.**",
         f"Sample rule: n<{VERY_SMALL_N} = very small (no conclusions); n<{min_n} = small (indicative only). "
         "Model changes require out-of-sample evidence with n>=min_n fixtures and a 95% CI excluding zero.", ""]
    q = lambda sql, *a: con.execute(sql, a).fetchone()[0]
    L += ["## Activity this week", md_table(["item", "count"], [
        ["fixtures kicked off", q("SELECT COUNT(*) FROM fixtures WHERE kickoff_utc>=? AND kickoff_utc<?", s, e)],
        ["predictions recorded", q("SELECT COUNT(*) FROM predictions WHERE created_at>=? AND created_at<?", s, e)],
        ["odds snapshots", q("SELECT COUNT(*) FROM odds WHERE captured_at>=? AND captured_at<?", s, e)],
        ["research reports", q("SELECT COUNT(*) FROM reports WHERE created_at>=? AND created_at<?", s, e)],
        ["recommendations proposed", q("SELECT COUNT(*) FROM recommendations WHERE created_at>=? AND created_at<?", s, e)],
        ["  approved", q("SELECT COUNT(*) FROM recommendations WHERE status='approved' AND decided_at>=? AND decided_at<?", s, e)],
        ["  rejected", q("SELECT COUNT(*) FROM recommendations WHERE status='rejected' AND decided_at>=? AND decided_at<?", s, e)],
        ["audit events (all time)", q("SELECT COUNT(*) FROM audit_log")]]), ""]
    wk_p, all_p = load_prediction_records(con, s, e), load_prediction_records(con, None, e)
    wk_t, all_t = load_trade_records(con, s, e), load_trade_records(con, None, e)
    L += ["## Headline numbers", md_table(PRED_H, [pred_row("this week", prob_metrics(wk_p, min_n)), pred_row("all time", prob_metrics(all_p, min_n))]),
          "", md_table(TRADE_H, [trade_row("this week", trade_metrics(wk_t, bankroll, min_n)), trade_row("all time", trade_metrics(all_t, bankroll, min_n))]), ""]
    # segment classification (cumulative - weekly samples are almost always too small)
    cls = defaultdict(list); pred_seg = []
    for dim in ("competition", "market", "bookmaker"):
        for seg, rs in breakdown(all_t, dim).items():
            m = trade_metrics(rs, bankroll, min_n); c = classify_trades(m, min_n)
            if c:
                cls[c].append((f"{dim}={seg}", m))
    for dim in ("competition", "market", "model"):
        for seg, rs in breakdown(all_p, dim).items():
            m = prob_metrics(rs, min_n)
            if m.get("brier_skill") is not None:
                pred_seg.append((f"{dim}={seg}", m))
    def tline(name, m):
        return (f"- **{name}**: n={m['n']}, yield {f3(m['yield_'], True)} (95% CI {f3(m['yield_ci'][0], True)} to "
                f"{f3(m['yield_ci'][1], True)}), CLV {f3(m.get('clv_pct'), True)}, P&L {m['pnl']:+.2f}u {('- ' + m['flag']) if m['flag'] else ''}")
    def pline(name, m):
        lo, hi = m["vs_market_ci"]
        return (f"- **{name}**: n={m['n']} selections / {m['vs_market_fixtures']} fixtures, Brier {f3(m['brier'])} vs no-vig closing market "
                f"{f3(m['market_brier'])} (skill {f3(m['brier_skill'], True)}; paired diff 95% CI {f3(lo)} to {f3(hi)}) "
                f"{('- ' + m['flag']) if m['flag'] else ''}")
    def pclass(m):
        lo, hi = m["vs_market_ci"]
        if m["vs_market_fixtures"] < min_n or lo is None:
            return "small"
        return "working" if hi < 0 else "not_working" if lo > 0 else "inconclusive"
    L += ["## What is working (cumulative)"]
    work = [tline(*x) for x in cls["working"]] + [pline(*x) for x in pred_seg if pclass(x[1]) == "working"]
    L += work or ["- Nothing has yet demonstrated a statistically reliable edge (yield/CLV CI > 0, or Brier reliably better than the closing market)."]
    if cls["promising_small"]:
        L += ["", "_Promising but small samples (positive yield and CLV, not yet reliable):_"] + [tline(*x) for x in cls["promising_small"]]
    L += ["", "## What is not working (cumulative)"]
    bad = [tline(*x) for x in cls["not_working"]] + [pline(*x) for x in pred_seg if pclass(x[1]) == "not_working"]
    L += bad or ["- No segment is reliably negative."]
    if cls["concerning_small"]:
        L += ["", "_Concerning but small samples (negative yield and CLV):_"] + [tline(*x) for x in cls["concerning_small"]]
    inc = ["predictions:" + x[0] for x in pred_seg if pclass(x[1]) in ("inconclusive", "small")] + ["trades:" + x[0] for x in cls["inconclusive"]]
    if inc:
        L += ["", f"_Inconclusive (CI spans zero or sample too small): {', '.join(inc)}_"]
    L += ["", "## Biggest weaknesses"]
    segs = [(n, m) for v in cls.values() for n, m in v]
    for n, m in sorted(segs, key=lambda x: x[1]["pnl"])[:3]:
        if m["pnl"] < 0:
            L.append(f"- Largest loss: {tline(n, m)[2:]}")
    if pred_seg:
        n, m = min(pred_seg, key=lambda x: x[1]["brier_skill"])
        if m["brier_skill"] < 0:
            L.append(f"- Weakest probability model segment: {pline(n, m)[2:]}")
    cal = [c for c in calibration(all_p) if c["n"] >= 30]
    for c in sorted(cal, key=lambda c: -abs(c["gap"]))[:2]:
        L.append(f"- Calibration gap: bin {c['bin']} predicted {c['mean_pred']:.3f}, observed {c['observed']:.3f} (n={c['n']}, gap {c['gap']:+.3f})")
    bk = [(n, m) for n, m in segs if n.startswith("bookmaker=") and m.get("clv_pct") is not None]
    if bk:
        n, m = min(bk, key=lambda x: x[1]["clv_pct"]); L.append(f"- Worst CLV bookmaker: {n} CLV {f3(m['clv_pct'], True)} (n={m['n']})")
    exps = con.execute("SELECT * FROM experiments ORDER BY id").fetchall()
    def exp_block(x):
        lines = [f"- **#{x['id']} {x['name']}** [{x['status']}] (agent: {x['assigned_agent'] or '-'}) - {x['hypothesis'] or ''}"]
        if x["baseline_model_version_id"] and x["candidate_model_version_id"]:
            c = compare_models(con, x["baseline_model_version_id"], x["candidate_model_version_id"], x["oos_start"], e, min_n)
            lines.append(f"  - OOS from {c['oos_start']}: {c['n_fixtures']} fixtures / {c['n_rows']} selections; Brier diff (cand-base) "
                         f"{f3(c['brier_diff'])} (95% CI {f3(c['ci'][0])} to {f3(c['ci'][1])}); log-loss diff {f3(c['logloss_diff'])}")
            lines.append(f"  - Verdict: **{c['verdict']}**")
        if x["conclusion"]:
            lines.append(f"  - Conclusion: {x['conclusion']}")
        return lines
    L += ["", "## Investigations in progress"]
    inv = [l for x in exps if x["status"] in ("investigating", "paused") for l in exp_block(x)]
    L += inv or ["- None."]
    L += ["", "## Model changes - measurable out-of-sample improvement?"]
    dec = [l for x in exps if x["status"] in ("accepted", "rejected") for l in exp_block(x)]
    L += dec or ["- No model changes decided yet."]
    sh = load_trade_records(con, None, e, shadow=True)
    if sh:
        L += ["", "## Shadow picks (withdrawn pre-kickoff; excluded from ROI)", md_table(TRADE_H, [trade_row("shadow", trade_metrics(sh, bankroll, min_n))])]
    L += ["", "## Data integrity checks"]
    L += [f"- Fixtures past kickoff+3h without result (not cancelled/postponed): {q(chr(10).join(['SELECT COUNT(*) FROM fixtures f WHERE f.kickoff_utc < ? AND f.status NOT IN (\'POSTPONED\',\'CANCELLED\',\'ABANDONED\') AND NOT EXISTS (SELECT 1 FROM results r WHERE r.fixture_id=f.id)']), (end - dt.timedelta(hours=3)).strftime('%Y-%m-%dT%H:%M:%SZ'))}",
          f"- Open paper trades: {q('SELECT COUNT(*) FROM paper_trades WHERE outcome=?', 'OPEN')}",
          f"- Recommendations awaiting decision: {q('SELECT COUNT(*) FROM recommendations WHERE status=?', 'proposed')}",
          f"- Predictions made after kickoff (excluded from metrics): {q('SELECT COUNT(*) FROM predictions p JOIN fixtures f ON f.id=p.fixture_id WHERE p.created_at > f.kickoff_utc')}",
          f"- Settled trades without closing odds (no CLV): {sum(1 for t in all_t if t['clv_pct'] is None)} of {len(all_t)}"]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- AH line comparison

AH_COMMISSION = 0.05   # Betfair Exchange commission on net winnings

def resolve_competition(con, ref):
    r = con.execute("SELECT id FROM competitions WHERE name=? OR code=?", (ref, ref)).fetchone()
    if not r:
        raise ValueError(f"unknown competition {ref!r}")
    return r[0]

def add_ah_line(con, fixture_id, model, snapshot, bf_line, captured_at, source,
                lh=None, la=None, rho=None, model_line=None, model_home_price=None, model_cover_prob_at_bf=None,
                bf_back_home=None, bf_lay_home=None, bf_back_away=None, bf_lay_away=None,
                bf_liquidity_gbp=None, bf_lay_liquidity_gbp=None, odds_id=None,
                specialist_confidence=None, stake_gbp=None, stake_selection=None, stake_odds=None,
                stake_ev_pct=None, stake_ev_gbp=None, commission=AH_COMMISSION, notes=None, agent="manager"):
    """Insert one immutable model-vs-Betfair AH snapshot. Give lambdas (lh, la[, rho]) to compute the model
    side from the Dixon-Coles goal matrix, or give model_line (+ optional price / cover prob) directly."""
    fixture_row(con, fixture_id)
    snapshot = snapshot.lower()
    if snapshot not in ("morning", "close"):
        raise ValueError("snapshot must be morning or close")
    bf_line = float(bf_line)
    if not ahline.is_quarter_step(bf_line):
        raise ValueError("bf_line must be a multiple of 0.25")
    if not source:
        raise ValueError("source is required")
    captured_at = utc(captured_at)
    if not captured_at:
        raise ValueError("captured_at is required")
    dist = None
    if lh is not None and la is not None:
        dist = ahline.margin_dist(ahline.dc_matrix(float(lh), float(la), float(rho or 0.0)))
        fl = ahline.fair_line(dist)
        if model_line is not None and abs(float(model_line) - fl["line"]) > 1e-9:
            raise ValueError(f"model_line {model_line} disagrees with lambdas' fair line {fl['line']}")
        model_line, model_home_price = fl["line"], fl["home_price"]
        model_cover_prob_at_bf = ahline.cover_prob(dist, bf_line)
    if model_line is None:
        raise ValueError("give lambdas (--lh/--la) or --model-line")
    model_line = float(model_line)
    if not ahline.is_quarter_step(model_line):
        raise ValueError("model_line must be a multiple of 0.25")
    imp, method = ahline.implied_home_prob(bf_back_home, bf_lay_home, bf_back_away, bf_lay_away)
    gap_goals = model_line - bf_line
    gap_prob = (model_cover_prob_at_bf - imp) if (model_cover_prob_at_bf is not None and imp is not None) else None
    if stake_selection:
        stake_selection = stake_selection.upper()
        if stake_selection not in ("HOME", "AWAY", "NONE"):
            raise ValueError("stake_selection must be HOME, AWAY or NONE")
        if stake_selection != "NONE" and stake_odds is None:
            stake_odds = bf_back_home if stake_selection == "HOME" else bf_back_away
        if stake_selection != "NONE" and dist is not None and stake_odds and stake_ev_pct is None:
            stake_ev_pct = 100 * ahline.expected_return(dist, bf_line, float(stake_odds), commission, stake_selection)
        if stake_ev_pct is not None and stake_gbp is not None and stake_ev_gbp is None:
            stake_ev_gbp = stake_gbp * stake_ev_pct / 100
    vals = dict(fixture_id=fixture_id, model_version_id=resolve_model(con, model), snapshot=snapshot,
                model_lambda_home=lh, model_lambda_away=la, model_rho=rho, model_line=model_line,
                model_home_price=model_home_price, model_cover_prob_at_bf=model_cover_prob_at_bf, bf_line=bf_line,
                bf_back_home=bf_back_home, bf_lay_home=bf_lay_home, bf_back_away=bf_back_away, bf_lay_away=bf_lay_away,
                bf_liquidity_gbp=bf_liquidity_gbp, bf_lay_liquidity_gbp=bf_lay_liquidity_gbp, bf_implied_prob=imp,
                bf_prob_method=method, gap_goals=gap_goals, gap_prob=gap_prob, specialist_confidence=specialist_confidence,
                stake_gbp=stake_gbp, stake_selection=stake_selection, stake_odds=stake_odds, stake_ev_pct=stake_ev_pct,
                stake_ev_gbp=stake_ev_gbp, commission=commission, captured_at_utc=captured_at, source=source,
                odds_id=odds_id, notes=notes, agent=agent)
    with tx(con, agent):
        return con.execute(f"INSERT INTO ah_lines({','.join(vals)}) VALUES({','.join('?' * len(vals))})",
                           list(vals.values())).lastrowid

def add_context(con, category, note, status, source, captured_at=None, fixture_id=None, team=None,
                expected_line_impact=None, agent="match_intelligence"):
    if fixture_id is not None:
        fixture_row(con, fixture_id)
    status = status.lower()
    if status not in ("confirmed", "speculative"):
        raise ValueError("confirmed_or_speculative must be 'confirmed' or 'speculative'")
    if not source:
        raise ValueError("source is required")
    with tx(con, agent):
        return con.execute("INSERT INTO context_notes(fixture_id,team,category,note,confirmed_or_speculative,expected_line_impact,"
                           "source,captured_at_utc,agent) VALUES(?,?,?,?,?,?,?,?,?)",
                           (fixture_id, team, category, note, status, expected_line_impact, source,
                            utc(captured_at) or now_utc(), agent)).lastrowid

AH_SHEET_COLS = ["fixture_id", "kickoff_utc", "competition", "home_team", "away_team", "model_version", "model_ah_line",
                 "model_home_price", "betfair_ah_line", "betfair_back", "betfair_lay", "betfair_liquidity_gbp", "snapshot",
                 "gap_goals", "flag", "specialist_confidence", "stake_gbp", "stake_selection", "stake_odds", "stake_ev_pct",
                 "stake_ev_gbp", "result_score", "model_line_outcome", "betfair_line_outcome", "notes"]

def load_ah_rows(con, frm=None, to=None, model=None, competition=None, latest_only=True):
    """ah_lines joined with fixture/result; latest row per (fixture, model, snapshot) unless latest_only=False.
    Adds derived home_goal_diff and HOME-side outcomes at the model line and the Betfair line."""
    q = """SELECT l.*, f.kickoff_utc, c.name AS competition, h.name AS home_team, a.name AS away_team,
           mv.name||':'||mv.version AS model_version, r.home_goals, r.away_goals
           FROM ah_lines l JOIN fixtures f ON f.id=l.fixture_id JOIN competitions c ON c.id=f.competition_id
           JOIN teams h ON h.id=f.home_team_id JOIN teams a ON a.id=f.away_team_id
           JOIN model_versions mv ON mv.id=l.model_version_id LEFT JOIN results r ON r.fixture_id=f.id WHERE 1=1"""
    args = []
    if frm: q += " AND f.kickoff_utc >= ?"; args.append(utc(frm))
    if to: q += " AND f.kickoff_utc < ?"; args.append(utc(to))
    if model: q += " AND l.model_version_id = ?"; args.append(resolve_model(con, model))
    if competition: q += " AND f.competition_id = ?"; args.append(resolve_competition(con, competition))
    q += " ORDER BY f.kickoff_utc, l.fixture_id, mv.id, l.snapshot DESC, l.captured_at_utc, l.id"
    rows = [dict(r) for r in con.execute(q, args)]
    if latest_only:
        last = {}
        for r in rows:
            last[(r["fixture_id"], r["model_version_id"], r["snapshot"])] = r
        rows = [r for r in rows if last[(r["fixture_id"], r["model_version_id"], r["snapshot"])] is r]
    for r in rows:
        r["flag"] = ahline.flag_for_gap(r["gap_goals"])
        if r["home_goals"] is not None:
            r["home_goal_diff"] = r["home_goals"] - r["away_goals"]
            r["result_score"] = f"{r['home_goals']}-{r['away_goals']}"
            r["model_line_outcome"] = ahline.ah_outcome(r["home_goals"], r["away_goals"], r["model_line"])
            r["betfair_line_outcome"] = ahline.ah_outcome(r["home_goals"], r["away_goals"], r["bf_line"])
        else:
            r["home_goal_diff"] = r["result_score"] = r["model_line_outcome"] = r["betfair_line_outcome"] = None
    return rows

def ah_sheet_row(r):
    return {"fixture_id": r["fixture_id"], "kickoff_utc": r["kickoff_utc"], "competition": r["competition"],
            "home_team": r["home_team"], "away_team": r["away_team"], "model_version": r["model_version"],
            "model_ah_line": r["model_line"], "model_home_price": None if r["model_home_price"] is None else round(r["model_home_price"], 3),
            "betfair_ah_line": r["bf_line"], "betfair_back": r["bf_back_home"], "betfair_lay": r["bf_lay_home"],
            "betfair_liquidity_gbp": r["bf_liquidity_gbp"], "snapshot": r["snapshot"], "gap_goals": r["gap_goals"],
            "flag": r["flag"], "specialist_confidence": r["specialist_confidence"], "stake_gbp": r["stake_gbp"],
            "stake_selection": r["stake_selection"], "stake_odds": r["stake_odds"],
            "stake_ev_pct": None if r["stake_ev_pct"] is None else round(r["stake_ev_pct"], 2),
            "stake_ev_gbp": None if r["stake_ev_gbp"] is None else round(r["stake_ev_gbp"], 2),
            "result_score": r["result_score"], "model_line_outcome": r["model_line_outcome"],
            "betfair_line_outcome": r["betfair_line_outcome"], "notes": r["notes"]}

def _fmtp(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"

def ah_report(con, frm=None, to=None, model=None, competition=None, only_flagged=False):
    rows = load_ah_rows(con, frm, to, model, competition)
    if only_flagged:
        rows = [r for r in rows if r["flag"]]
    L = [f"# AH line comparison ({frm or 'start'} -> {to or 'end'})", "",
         "gap = model line - Betfair line (home perspective; negative = model rates HOME stronger). "
         "|gap| >= 0.5 FLAG, >= 0.25 WATCH. Research signal only - not a bet instruction.", ""]
    H = ["fixture", "kickoff (UTC)", "comp", "model", "snap", "model line", "fair px", "BF line", "back/lay", "liq £",
         "gap", "gap prob", "flag", "conf", "stake", "result", "model-line / BF-line outcome"]
    out = []
    for r in rows:
        stake = "" if not r["stake_selection"] or r["stake_selection"] == "NONE" else \
            f"£{r['stake_gbp'] or 0:g} {r['stake_selection']} @{r['stake_odds']} EV {_fmtp(r['stake_ev_pct'], 1)}%"
        out.append([f"{r['fixture_id']} {r['home_team']} v {r['away_team']}", r["kickoff_utc"][:16], r["competition"],
                    r["model_version"], r["snapshot"], ahline.fmt_line(r["model_line"]), _fmtp(r["model_home_price"]),
                    ahline.fmt_line(r["bf_line"]), f"{r['bf_back_home'] or '-'}/{r['bf_lay_home'] or '-'}",
                    "" if r["bf_liquidity_gbp"] is None else f"{r['bf_liquidity_gbp']:.0f}",
                    f"{r['gap_goals']:+.2f}", "" if r["gap_prob"] is None else f"{100 * r['gap_prob']:+.1f}pp",
                    r["flag"], r["specialist_confidence"] or "", stake, r["result_score"] or "",
                    f"{r['model_line_outcome']} / {r['betfair_line_outcome']}" if r["result_score"] else ""])
    L.append(md_table(H, out) if out else "_no AH line rows in range_")
    return "\n".join(L) + "\n", rows

def _ret(outcome):
    return ahline.outcome_return(outcome, 2.0, 0.0)

def _agg(errs):
    n = len(errs)
    if not n:
        return None
    return {"n": n, "mean": sum(errs) / n, "mae": sum(abs(e) for e in errs) / n, "flag": sample_flag(n)}

def ah_review(con, model=None, frm=None, to=None, competition=None, min_n=MIN_N):
    """Line accuracy & bias over SETTLED fixtures: model line vs Betfair CLOSING line; flagged-game cover rate
    (morning flags) and Betfair line movement morning->close toward/away from our line."""
    rows = [r for r in load_ah_rows(con, frm, to, model, competition) if r["home_goals"] is not None]
    by = defaultdict(dict)
    for r in rows:
        by[(r["fixture_id"], r["model_version_id"])][r["snapshot"]] = r
    out = {"generated_at": now_utc(), "n_settled_fixture_models": len(by), "models": {}}
    for mid in sorted({k[1] for k in by}):
        pairs = {k: v for k, v in by.items() if k[1] == mid}
        close = [v["close"] for v in pairs.values() if "close" in v]
        name = (close or [next(iter(v.values())) for v in pairs.values()])[0]["model_version"]
        M = {"n_fixtures": len(pairs), "n_with_close": len(close)}
        errs = [c["gap_goals"] for c in close]
        M["overall"] = _agg(errs)
        pg = [c["gap_prob"] for c in close if c["gap_prob"] is not None]
        M["gap_prob_at_close"] = _agg(pg)
        seg = defaultdict(list)
        for c in close:
            seg[("team", c["home_team"])].append(c["gap_goals"])        # team perspective: negative = we rate team stronger
            seg[("team", c["away_team"])].append(-c["gap_goals"])
            fav = "home fav (BF line<0)" if c["bf_line"] < 0 else "home dog (BF line>0)" if c["bf_line"] > 0 else "level (BF line 0)"
            seg[("home_fav_dog", fav)].append(c["gap_goals"])
            seg[("competition", c["competition"])].append(c["gap_goals"])
            g = c["gap_goals"]
            b = "|gap|>=0.5 model rates home stronger" if g <= -0.5 else "gap -0.25" if g == -0.25 else "gap 0" if g == 0 else \
                "gap +0.25" if g == 0.25 else "|gap|>=0.5 model rates away stronger"
            seg[("gap_bucket", b)].append(g)
        M["by"] = defaultdict(dict)
        for (dim, k), v in sorted(seg.items()):
            M["by"][dim][k] = _agg(v)
        # flagged games (morning flag preferred: that is when the digest is issued)
        fl = []
        for v in pairs.values():
            s = v.get("morning") or v.get("close")
            if s and abs(s["gap_goals"]) >= 0.5 - 1e-9:
                side = "HOME" if s["gap_goals"] < 0 else "AWAY"
                o = ahline.ah_outcome(s["home_goals"], s["away_goals"], s["bf_line"], side)
                px = s["bf_back_home"] if side == "HOME" else s["bf_back_away"]
                fl.append((o, _ret(o), ahline.outcome_return(o, px, s["commission"]) if px else None))
        cnt = defaultdict(int)
        for o, _, _ in fl:
            cnt[o] += 1
        pnl = [p for _, _, p in fl if p is not None]
        M["flagged"] = {"n": len(fl), "outcomes": dict(cnt),
                        "cover_rate": (sum(1 for o, _, _ in fl if o in ("WIN", "HALF_WIN")) / len(fl)) if fl else None,
                        "mean_return_at_evens": (sum(r for _, r, _ in fl) / len(fl)) if fl else None,
                        "n_priced": len(pnl), "mean_return_at_bf_back_after_comm": (sum(pnl) / len(pnl)) if pnl else None,
                        "flag": sample_flag(len(fl), min_n)}
        # line movement morning -> close
        mv = defaultdict(int)
        for v in pairs.values():
            if "morning" in v and "close" in v:
                m0, c1 = v["morning"], v["close"]
                want = m0["model_line"] - m0["bf_line"]
                move = c1["bf_line"] - m0["bf_line"]
                if move == 0 and m0["bf_line"] == c1["bf_line"] and m0["bf_implied_prob"] is not None and c1["bf_implied_prob"] is not None \
                        and m0["model_cover_prob_at_bf"] is not None:
                    want = m0["model_cover_prob_at_bf"] - m0["bf_implied_prob"]; move = c1["bf_implied_prob"] - m0["bf_implied_prob"]
                    # same line: higher home cover prob == line moving toward home (more negative), sign flip
                    want, move = -want, -move
                if abs(move) < 1e-9 or abs(want) < 1e-9:
                    mv["no_move_or_no_view"] += 1
                elif (move > 0) == (want > 0):
                    mv["toward_model"] += 1
                else:
                    mv["away_from_model"] += 1
        n_mv = sum(mv.values())
        M["line_movement"] = dict(mv, n=n_mv, flag=sample_flag(n_mv, min_n))
        out["models"][name] = M
    return out

def ah_review_markdown(rv, min_n=MIN_N):
    L = [f"# AH line review (generated {rv['generated_at']})", "",
         "Error = model fair line - Betfair CLOSING main line (goals, home perspective; negative = model rates the home "
         "side / named team stronger than Betfair). Settled fixtures only. "
         f"Samples n<{VERY_SMALL_N} = no conclusions; n<{min_n} = indicative only.", ""]
    if not rv["models"]:
        L.append("_no settled fixtures with AH line rows yet_")
    for name, M in rv["models"].items():
        L += [f"## {name}", f"- fixtures: {M['n_fixtures']} (with closing snapshot: {M['n_with_close']})"]
        o = M["overall"]
        if o:
            L.append(f"- mean error {o['mean']:+.3f} goals, MAE {o['mae']:.3f} goals (n={o['n']}) {o['flag']}")
        if M["gap_prob_at_close"]:
            g = M["gap_prob_at_close"]
            L.append(f"- cover-prob gap at Betfair closing line: mean {100*g['mean']:+.1f}pp, mean abs {100*g['mae']:.1f}pp (n={g['n']})")
        for dim, segs in M["by"].items():
            L += ["", f"### bias by {dim}", md_table(["segment", "n", "mean error", "MAE", "flag"],
                  [[k, v["n"], f"{v['mean']:+.3f}", f"{v['mae']:.3f}", v["flag"]] for k, v in sorted(segs.items(), key=lambda kv: -kv[1]["n"])])]
        f = M["flagged"]
        L += ["", "### flagged games (|gap|>=0.5 at morning snapshot; side the model prefers, at Betfair's line)",
              f"- n={f['n']} outcomes={f['outcomes']} cover rate={_fmtp(f['cover_rate'])} "
              f"mean return @evens={_fmtp(f['mean_return_at_evens'])} mean return @BF back after commission="
              f"{_fmtp(f['mean_return_at_bf_back_after_comm'])} (priced n={f['n_priced']}) {f['flag']}"]
        m = M["line_movement"]
        L += ["", "### Betfair line movement morning -> close",
              f"- toward our line {m.get('toward_model', 0)}, away {m.get('away_from_model', 0)}, "
              f"no move/no view {m.get('no_move_or_no_view', 0)} (n={m['n']}) {m['flag']}", ""]
    return "\n".join(L) + "\n"

# ----------------------------------------------------------------------------- export

def export_csv(con, outdir=EXPORT_DIR):
    os.makedirs(outdir, exist_ok=True)
    written = {}
    for tab, sql in SHEET_VIEWS.items():
        cur = con.execute(sql); cols = [c[0] for c in cur.description]; rows = cur.fetchall()
        p = os.path.join(outdir, f"{tab}.csv")
        with open(p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(cols); w.writerows([list(r) for r in rows])
        written[tab] = len(rows)
    rows = [ah_sheet_row(r) for r in load_ah_rows(con, latest_only=False)]
    with open(os.path.join(outdir, "ah_lines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AH_SHEET_COLS); w.writeheader(); w.writerows(rows)
    written["ah_lines"] = len(rows)
    with open(os.path.join(outdir, "_manifest.json"), "w") as f:
        json.dump({"exported_at": now_utc(), "tabs": written,
                   "sheet_tab_names": {**{t: t for t in written}, **TAB_NAMES, **DERIVED_TABS}}, f, indent=2)
    return written

# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="fsys", description="Football research & PAPER-trading DB")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--actor", default=None, help="who is acting (for audit_log); defaults per command")
    sp = ap.add_subparsers(dest="cmd", required=True)
    def P(name, **kw):
        return sp.add_parser(name, **kw)
    def sel(p, line=True):
        p.add_argument("--fixture", type=int, required=True); p.add_argument("--market", required=True, choices=list(MARKETS))
        p.add_argument("--selection", required=True); p.add_argument("--line", type=float)

    P("init")
    p = P("add-fixture"); p.add_argument("--competition", required=True); p.add_argument("--home", required=True)
    p.add_argument("--away", required=True); p.add_argument("--kickoff", required=True, help="UTC, e.g. 2026-11-29T16:30Z")
    p.add_argument("--season"); p.add_argument("--stage"); p.add_argument("--ref"); p.add_argument("--status", default="SCHEDULED")
    p = P("set-status"); p.add_argument("fixture", type=int); p.add_argument("status", choices=FIXTURE_STATUSES)
    p = P("add-model"); p.add_argument("--name", required=True); p.add_argument("--version", required=True)
    p.add_argument("--description"); p.add_argument("--params", default="{}"); p.add_argument("--trained-until")
    p.add_argument("--status", default="candidate", choices=["active", "candidate", "retired"])
    p = P("set-model-status"); p.add_argument("model"); p.add_argument("status", choices=["active", "candidate", "retired"])
    p = P("add-prediction"); sel(p); p.add_argument("--prob", type=float, required=True); p.add_argument("--model", required=True)
    p.add_argument("--notes"); p.add_argument("--at")
    p = P("add-odds"); sel(p); p.add_argument("--bookmaker", required=True); p.add_argument("--odds", type=float, required=True)
    p.add_argument("--closing", action="store_true"); p.add_argument("--source"); p.add_argument("--at")
    p = P("mark-closing"); p.add_argument("fixture", type=int)
    p = P("add-report"); p.add_argument("--role", required=True, choices=ROLES); p.add_argument("--fixture", type=int)
    p.add_argument("--title"); g = p.add_mutually_exclusive_group(required=True); g.add_argument("--content"); g.add_argument("--file")
    p.add_argument("--at")
    p = P("recommend"); sel(p); p.add_argument("--bookmaker", required=True); p.add_argument("--odds", type=float, required=True)
    p.add_argument("--stake", type=float, required=True); p.add_argument("--prob", type=float); p.add_argument("--model")
    p.add_argument("--prediction-id", type=int); p.add_argument("--odds-id", type=int); p.add_argument("--rationale")
    p.add_argument("--at"); p.add_argument("--force", action="store_true")
    p.add_argument("--commission", type=float, default=0.0, help="exchange commission on net winnings, e.g. 0.05")
    for d in ("approve", "reject", "withdraw"):
        p = P(d); p.add_argument("rec_id", type=int); p.add_argument("--notes"); p.add_argument("--at")
    p = P("add-result"); p.add_argument("--fixture", type=int, required=True); p.add_argument("--home-goals", type=int, required=True)
    p.add_argument("--away-goals", type=int, required=True); p.add_argument("--source"); p.add_argument("--at")
    p = P("settle"); p.add_argument("--at")
    p = P("add-experiment"); p.add_argument("--name", required=True); p.add_argument("--hypothesis"); p.add_argument("--baseline")
    p.add_argument("--candidate"); p.add_argument("--oos-start"); p.add_argument("--agent")
    p = P("update-experiment"); p.add_argument("exp_id", type=int)
    p.add_argument("--status", choices=["investigating", "paused", "accepted", "rejected"]); p.add_argument("--conclusion")
    p = P("compare-models"); p.add_argument("--baseline", required=True); p.add_argument("--candidate", required=True)
    p.add_argument("--oos-start"); p.add_argument("--oos-end"); p.add_argument("--min-n", type=int, default=MIN_N)
    p = P("metrics"); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.add_argument("--model")
    p.add_argument("--by", default="competition,market,team,bookmaker,model,week,month"); p.add_argument("--bankroll", type=float, default=100.0)
    p.add_argument("--min-n", type=int, default=MIN_N); p.add_argument("--save", action="store_true", help="store snapshot in metrics table")
    p = P("weekly-report"); p.add_argument("--week-ending"); p.add_argument("--out"); p.add_argument("--bankroll", type=float, default=100.0)
    p.add_argument("--min-n", type=int, default=MIN_N)
    p = P("list"); p.add_argument("table", choices=list(SHEET_VIEWS)); p.add_argument("--limit", type=int, default=50)
    p = P("export"); p.add_argument("--out", default=EXPORT_DIR)
    p = P("add-ah-line", help="log one model-vs-Betfair AH snapshot (immutable)")
    p.add_argument("--fixture", type=int, required=True); p.add_argument("--model", required=True)
    p.add_argument("--snapshot", required=True, choices=["morning", "close"])
    p.add_argument("--bf-line", type=float, required=True, help="Betfair main AH line, HOME perspective")
    p.add_argument("--captured-at", required=True, help="Betfair capture time (UTC)"); p.add_argument("--source", required=True)
    p.add_argument("--lh", type=float); p.add_argument("--la", type=float); p.add_argument("--rho", type=float)
    p.add_argument("--model-line", type=float); p.add_argument("--model-price", type=float); p.add_argument("--model-cover-prob", type=float)
    for x in ("bf-back-home", "bf-lay-home", "bf-back-away", "bf-lay-away", "bf-liquidity", "bf-lay-liquidity"):
        p.add_argument("--" + x, type=float)
    p.add_argument("--odds-id", type=int); p.add_argument("--confidence", help="specialist confidence")
    p.add_argument("--stake", type=float); p.add_argument("--stake-selection", choices=["HOME", "AWAY", "NONE"])
    p.add_argument("--stake-odds", type=float); p.add_argument("--stake-ev-pct", type=float)
    p.add_argument("--commission", type=float, default=AH_COMMISSION); p.add_argument("--notes")
    p = P("add-context", help="log a team-news / context note (immutable)")
    p.add_argument("--fixture", type=int); p.add_argument("--team"); p.add_argument("--category", required=True)
    p.add_argument("--note", required=True); p.add_argument("--status", required=True, choices=["confirmed", "speculative"])
    p.add_argument("--impact", help="expected line impact (estimate), e.g. '+0.25 to away'")
    p.add_argument("--source", required=True); p.add_argument("--captured-at")
    for nm in ("ah-report", "ah-review"):
        p = P(nm); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.add_argument("--model")
        p.add_argument("--competition"); p.add_argument("--out"); p.add_argument("--json", action="store_true")
        p.add_argument("--min-n", type=int, default=MIN_N)
    p.add_argument("--save", action="store_true", help="also write reports/ah-review-<date>.md")
    sp.choices["ah-report"].add_argument("--date", help="UTC date YYYY-MM-DD (sets --from/--to)")
    sp.choices["ah-report"].add_argument("--flagged", action="store_true", help="only FLAG/WATCH rows")
    a = ap.parse_args(argv)

    if a.cmd == "init":
        con = init_db(a.db); dump_schema(con, os.path.join(os.path.dirname(os.path.abspath(a.db)), "schema.sql"))
        print(f"initialised {a.db}"); return 0
    if not os.path.exists(a.db):
        sys.exit(f"{a.db} not found - run `fsys.py --db {a.db} init` first")
    con = connect(a.db); act = a.actor
    c = a.cmd
    if c == "add-fixture":
        print(add_fixture(con, a.competition, a.home, a.away, a.kickoff, a.status, a.season, a.stage, a.ref, act or "manager"))
    elif c == "set-status": set_fixture_status(con, a.fixture, a.status, act or "manager")
    elif c == "add-model":
        print(add_model(con, a.name, a.version, a.description, json.loads(a.params), a.trained_until, a.status, act or "manager"))
    elif c == "set-model-status": set_model_status(con, resolve_model(con, a.model), a.status, act or "manager")
    elif c == "add-prediction":
        pid, late = add_prediction(con, a.fixture, a.market, a.selection, a.line, a.prob, a.model, act or "statistician", a.notes, a.at)
        print(pid); late and print("WARNING: prediction recorded after kickoff - excluded from metrics", file=sys.stderr)
    elif c == "add-odds":
        print(add_odds(con, a.fixture, a.market, a.selection, a.line, a.bookmaker, a.odds, a.at, a.closing, a.source, act or "odds_collector"))
    elif c == "mark-closing": print(f"{mark_closing(con, a.fixture, act or 'odds_collector')} closing snapshots flagged")
    elif c == "add-report":
        content = open(a.file).read() if a.file else a.content
        print(add_report(con, a.role, content, a.fixture, a.title, a.at))
    elif c == "recommend":
        print(recommend(con, a.fixture, a.market, a.selection, a.line, a.bookmaker, a.odds, a.stake, a.prob, a.model,
                        a.prediction_id, a.odds_id, a.rationale, act or "strategist", a.at, a.force, a.commission))
    elif c in ("approve", "reject", "withdraw"):
        st = con.execute("SELECT status FROM recommendations WHERE id=?", (a.rec_id,)).fetchone()
        if c == "withdraw" and st and st[0] == "approved":
            t = withdraw_approved(con, a.rec_id, a.notes, act or "manager", a.at)
            print(f"recommendation {a.rec_id} withdrawn; paper trade {t} flagged shadow (excluded from ROI)")
        else:
            t = decide(con, a.rec_id, {"approve": "approved", "reject": "rejected", "withdraw": "withdrawn"}[c], a.notes, act or "manager", a.at)
            print(f"recommendation {a.rec_id} {c}d" + (f"; paper trade {t} opened" if t else ""))
    elif c == "add-result": add_result(con, a.fixture, a.home_goals, a.away_goals, a.source, a.at, act or "manager"); print("ok")
    elif c == "settle":
        for tid, o, p in settle(con, a.at, act or "manager"):
            print(f"trade {tid}: {o} {p:+.2f}")
    elif c == "add-experiment":
        print(add_experiment(con, a.name, a.hypothesis, a.baseline, a.candidate, a.oos_start, a.agent, act or "manager"))
    elif c == "update-experiment": update_experiment(con, a.exp_id, a.status, a.conclusion, act or "manager")
    elif c == "compare-models": print(json.dumps(compare_models(con, a.baseline, a.candidate, a.oos_start, a.oos_end, a.min_n), indent=2))
    elif c == "metrics":
        print(metrics_markdown(con, a.frm, a.to, a.model, [d.strip() for d in a.by.split(",") if d.strip()], a.bankroll, a.min_n, a.save))
    elif c == "weekly-report":
        md = weekly_report(con, a.week_ending, a.bankroll, a.min_n)
        out = a.out or os.path.join(HERE, "reports", f"weekly-{utc(a.week_ending or now_utc())[:10]}.md")
        os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "w").write(md); print(out)
    elif c == "list":
        cur = con.execute(SHEET_VIEWS[a.table] + f" LIMIT {int(a.limit)}") if "ORDER BY" in SHEET_VIEWS[a.table] else con.execute(SHEET_VIEWS[a.table])
        cols = [d[0] for d in cur.description]
        print(md_table(cols, [["" if v is None else str(v)[:60] for v in r] for r in cur.fetchall()]))
    elif c == "add-ah-line":
        print(add_ah_line(con, a.fixture, a.model, a.snapshot, a.bf_line, a.captured_at, a.source, a.lh, a.la, a.rho,
                          a.model_line, a.model_price, a.model_cover_prob, a.bf_back_home, a.bf_lay_home, a.bf_back_away,
                          a.bf_lay_away, a.bf_liquidity, a.bf_lay_liquidity, a.odds_id, a.confidence, a.stake,
                          a.stake_selection, a.stake_odds, a.stake_ev_pct, None, a.commission, a.notes, act or "manager"))
    elif c == "add-context":
        print(add_context(con, a.category, a.note, a.status, a.source, a.captured_at, a.fixture, a.team, a.impact,
                          act or "match_intelligence"))
    elif c == "ah-report":
        frm, to = a.frm, a.to
        if a.date:
            d0 = dt.date.fromisoformat(a.date); frm, to = d0.isoformat(), (d0 + dt.timedelta(days=1)).isoformat()
        md, rows = ah_report(con, frm, to, a.model, a.competition, a.flagged)
        if a.json: print(json.dumps([ah_sheet_row(r) for r in rows], indent=2))
        else: print(md)
        if a.out: open(a.out, "w").write(md)
    elif c == "ah-review":
        rv = ah_review(con, a.model, a.frm, a.to, a.competition, a.min_n); md = ah_review_markdown(rv, a.min_n)
        print(json.dumps(rv, indent=2, default=str) if a.json else md)
        out = a.out or (os.path.join(HERE, "reports", f"ah-review-{now_utc()[:10]}.md") if a.save else None)
        if out: os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "w").write(md)
    elif c == "export":
        for tab, n in export_csv(con, a.out).items():
            print(f"{tab}.csv: {n} rows")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, sqlite3.IntegrityError) as e:
        sys.exit(f"error: {e}")
