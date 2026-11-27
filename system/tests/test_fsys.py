"""Unit + end-to-end tests. All data here is SYNTHETIC. Run: python3 -m unittest discover -s tests -v"""
import os, sqlite3, subprocess, sys, tempfile, unittest, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import fsys

class Settlement(unittest.TestCase):
    def t(self, m, s, l, hg, ag, exp):
        self.assertEqual(fsys.settle_outcome(m, s, l, hg, ag), exp, (m, s, l, hg, ag))
    def test_1x2_btts(self):
        self.t("1X2", "HOME", None, 2, 1, "WIN"); self.t("1X2", "DRAW", None, 1, 1, "WIN"); self.t("1X2", "AWAY", None, 2, 1, "LOSS")
        self.t("BTTS", "YES", None, 1, 1, "WIN"); self.t("BTTS", "YES", None, 1, 0, "LOSS"); self.t("BTTS", "NO", None, 0, 0, "WIN")
    def test_ou(self):
        self.t("OU", "OVER", 2.5, 2, 1, "WIN"); self.t("OU", "UNDER", 2.5, 2, 1, "LOSS"); self.t("OU", "OVER", 3.0, 2, 1, "PUSH")
        self.t("OU", "OVER", 2.25, 1, 1, "HALF_LOSS"); self.t("OU", "OVER", 2.75, 2, 1, "HALF_WIN"); self.t("OU", "UNDER", 2.75, 2, 1, "HALF_LOSS")
    def test_ah(self):
        self.t("AH", "HOME", -0.5, 1, 0, "WIN"); self.t("AH", "HOME", -1.0, 1, 0, "PUSH"); self.t("AH", "HOME", -0.75, 1, 0, "HALF_WIN")
        self.t("AH", "HOME", -0.25, 0, 0, "HALF_LOSS"); self.t("AH", "AWAY", 0.25, 0, 0, "HALF_WIN"); self.t("AH", "AWAY", 1.5, 2, 1, "WIN")
        self.t("AH", "AWAY", 0.0, 1, 1, "PUSH"); self.t("AH", "HOME", -1.25, 2, 1, "HALF_LOSS")
    def test_pnl(self):
        self.assertAlmostEqual(fsys.trade_pnl("WIN", 2, 2.5), 3.0); self.assertAlmostEqual(fsys.trade_pnl("HALF_WIN", 2, 2.0), 1.0)
        self.assertAlmostEqual(fsys.trade_pnl("WIN", 1, 2.17, 0.05), 1.1115); self.assertAlmostEqual(fsys.trade_pnl("LOSS", 1, 2.17, 0.05), -1)
        self.assertAlmostEqual(fsys.trade_pnl("HALF_LOSS", 2, 2.0), -1.0); self.assertEqual(fsys.trade_pnl("PUSH", 2, 2.0), 0)

class DB(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.db = os.path.join(self.d, "unit_SYNTHETIC.db"); self.con = fsys.init_db(self.db)
        self.m = fsys.add_model(self.con, "SYN", "1", params={"a": 1})
        self.f = fsys.add_fixture(self.con, "Premier League", "SYN Home", "SYN Away", "2030-01-01T15:00Z")
    def test_competitions_seeded(self):
        names = [r[0] for r in self.con.execute("SELECT name FROM competitions ORDER BY id")]
        self.assertEqual(names, ["Premier League", "FA Cup", "Champions League", "Europa League", "La Liga", "Serie A", "Ligue 1"])
        codes = dict(self.con.execute("SELECT name, code FROM competitions").fetchall())
        self.assertEqual((codes["La Liga"], codes["Serie A"], codes["Ligue 1"], codes["Premier League"]), ("LaLiga", "SerieA", "Ligue1", "PL"))
    def test_audit_written_and_append_only(self):
        n0 = self.con.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        fsys.add_prediction(self.con, self.f, "1X2", "HOME", None, 0.5, "SYN:1", at="2029-12-31")
        row = self.con.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual((row["entity"], row["action"], row["actor"]), ("predictions", "INSERT", "statistician"))
        self.assertEqual(json.loads(row["after_json"])["probability"], 0.5)
        self.assertGreater(self.con.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0], n0)
        for sql in ("UPDATE audit_log SET actor='x'", "DELETE FROM audit_log"):
            with self.assertRaises(sqlite3.IntegrityError): self.con.execute(sql)
    def test_permanence(self):
        pid, _ = fsys.add_prediction(self.con, self.f, "1X2", "HOME", None, 0.5, self.m, at="2029-12-31")
        for sql in (f"UPDATE predictions SET probability=0.9 WHERE id={pid}", f"DELETE FROM predictions WHERE id={pid}",
                    f"DELETE FROM fixtures WHERE id={self.f}", f"UPDATE model_versions SET params='{{}}' WHERE id={self.m}"):
            with self.assertRaises(sqlite3.IntegrityError, msg=sql): self.con.execute(sql)
    def test_update_audit_before_after(self):
        fsys.set_fixture_status(self.con, self.f, "POSTPONED", actor="manager")
        r = self.con.execute("SELECT * FROM audit_log WHERE entity='fixtures' AND action='UPDATE'").fetchone()
        self.assertEqual(json.loads(r["before_json"])["status"], "SCHEDULED"); self.assertEqual(json.loads(r["after_json"])["status"], "POSTPONED")
    def test_validation(self):
        with self.assertRaises(ValueError): fsys.add_prediction(self.con, self.f, "OU", "OVER", None, 0.5, self.m)
        with self.assertRaises(ValueError): fsys.add_prediction(self.con, self.f, "1X2", "OVER", None, 0.5, self.m)
        with self.assertRaises(sqlite3.IntegrityError): fsys.add_odds(self.con, self.f, "1X2", "HOME", None, "B", 0.9)
    def test_recommendation_flow_and_settle(self):
        rid = fsys.recommend(self.con, self.f, "AH", "HOME", -0.75, "SYN-Book", 2.0, 2, prob=0.6, model=self.m, at="2029-12-31")
        r = self.con.execute("SELECT * FROM recommendations WHERE id=?", (rid,)).fetchone()
        self.assertAlmostEqual(r["implied_prob"], 0.5); self.assertAlmostEqual(r["edge"], 0.1); self.assertAlmostEqual(r["expected_value"], 0.2)
        tid = fsys.decide(self.con, rid, "approved", "ok")
        with self.assertRaises(ValueError): fsys.decide(self.con, rid, "rejected")
        with self.assertRaises(sqlite3.IntegrityError): self.con.execute("UPDATE recommendations SET status='rejected' WHERE id=?", (rid,))
        with self.assertRaises(ValueError):
            fsys.recommend(self.con, self.f, "1X2", "HOME", None, "B", 2.0, 1, prob=0.6, at="2030-01-02")  # after kickoff
        fsys.add_result(self.con, self.f, 1, 0)
        self.assertEqual(fsys.settle(self.con), [(tid, "HALF_WIN", 1.0)])
        self.assertEqual(fsys.settle(self.con), [])
    def test_withdraw_approved_becomes_shadow(self):
        rid = fsys.recommend(self.con, self.f, "1X2", "HOME", None, "B", 2.0, 1, prob=0.6, at="2029-12-31")
        tid = fsys.decide(self.con, rid, "approved", "ok")
        self.assertEqual(fsys.withdraw_approved(self.con, rid, "changed mind", at="2029-12-31T12:00Z"), tid)
        with self.assertRaises(sqlite3.IntegrityError): self.con.execute("UPDATE recommendations SET status='approved' WHERE id=?", (rid,))
        fsys.add_result(self.con, self.f, 1, 0); self.assertEqual(fsys.settle(self.con)[0][1], "WIN")
        self.assertEqual(fsys.load_trade_records(self.con), []); self.assertEqual(len(fsys.load_trade_records(self.con, shadow=True)), 1)
        self.assertIn("ok | WITHDRAWN: changed mind", self.con.execute("SELECT manager_notes FROM recommendations").fetchone()[0])
    def test_void_on_cancel(self):
        rid = fsys.recommend(self.con, self.f, "1X2", "HOME", None, "B", 2.0, 1, prob=0.6, at="2029-12-31")
        fsys.decide(self.con, rid, "approved"); fsys.set_fixture_status(self.con, self.f, "CANCELLED")
        self.assertEqual(fsys.settle(self.con)[0][1:], ("VOID", 0.0))

class Metrics(unittest.TestCase):
    """Hand-checkable numbers on a tiny SYNTHETIC set."""
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.con = fsys.init_db(os.path.join(self.d, "m_SYNTHETIC.db"))
        c = self.con; self.m = fsys.add_model(c, "SYN", "1")
        f1 = fsys.add_fixture(c, "FA Cup", "SYN A", "SYN B", "2030-01-01T15:00Z")
        f2 = fsys.add_fixture(c, "FA Cup", "SYN C", "SYN D", "2030-01-02T15:00Z")
        for f, probs in ((f1, (0.6, 0.25, 0.15)), (f2, (0.5, 0.3, 0.2))):
            for s, p in zip(("HOME", "DRAW", "AWAY"), probs):
                fsys.add_prediction(c, f, "1X2", s, None, p, self.m, at="2029-12-30")
            fsys.add_prediction(c, f, "1X2", "HOME", None, 0.99, self.m, at="2030-01-05")  # post-kickoff: must be ignored
            for bk in ("B1", "B2"):  # closing 2.0 / 4.0 / 4.0 -> no-vig 0.5/0.25/0.25
                for s, o in zip(("HOME", "DRAW", "AWAY"), (2.0, 4.0, 4.0)):
                    fsys.add_odds(c, f, "1X2", s, None, bk, o, at="2029-12-31T23:00Z", closing=True)
        fsys.add_result(c, f1, 2, 0); fsys.add_result(c, f2, 0, 1)
        r1 = fsys.recommend(c, f1, "1X2", "HOME", None, "B1", 2.2, 1, prob=0.6, at="2029-12-30")
        r2 = fsys.recommend(c, f2, "1X2", "HOME", None, "B2", 1.8, 1, prob=0.5, at="2029-12-30")
        fsys.decide(c, r1, "approved"); fsys.decide(c, r2, "approved"); fsys.settle(c)
    def test_prob_metrics(self):
        m = fsys.prob_metrics(fsys.load_prediction_records(self.con))
        exp = ((0.4**2 + 0.25**2 + 0.15**2) + (0.5**2 + 0.3**2 + 0.8**2)) / 6
        self.assertEqual(m["n"], 6); self.assertAlmostEqual(m["brier"], exp); self.assertAlmostEqual(m["accuracy"], 0.5)
        mk = ((0.25 + 0.0625 + 0.0625) + (0.25 + 0.0625 + 0.5625)) / 6
        self.assertAlmostEqual(m["market_brier"], mk); self.assertIn("VERY SMALL", m["flag"])
    def test_trade_metrics_clv(self):
        tm = fsys.trade_metrics(fsys.load_trade_records(self.con), bankroll=100)
        self.assertAlmostEqual(tm["pnl"], 0.2); self.assertAlmostEqual(tm["yield_"], 0.1); self.assertAlmostEqual(tm["roi"], 0.002)
        self.assertAlmostEqual(tm["clv_pct"], ((2.2 / 2 - 1) + (1.8 / 2 - 1)) / 2); self.assertAlmostEqual(tm["beat_close_rate"], 0.5)
    def test_calibration_bins(self):
        cal = {c["bin"]: c for c in fsys.calibration(fsys.load_prediction_records(self.con))}
        self.assertEqual(cal["0.5-0.6"]["n"], 1); self.assertEqual(cal["0.6-0.7"]["observed"], 1.0)
    def test_breakdowns(self):
        recs = fsys.load_prediction_records(self.con)
        self.assertEqual(set(fsys.breakdown(recs, "team")), {"SYN A", "SYN B", "SYN C", "SYN D"})
        self.assertEqual(list(fsys.breakdown(recs, "month")), ["2030-01"])
        self.assertEqual(set(fsys.breakdown(fsys.load_trade_records(self.con), "bookmaker")), {"B1", "B2"})

class SyntheticEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.db = os.path.join(cls.d, "e2e_SYNTHETIC.db")
        import make_synthetic; cls.con, cls.n = make_synthetic.build(cls.db, n_weeks=6)
    def cli(self, *a):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "fsys.py"), "--db", self.db, *a], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr); return r.stdout
    def test_cli_flow(self):
        fid = int(self.cli("add-fixture", "--competition", "Champions League", "--home", "SYN X", "--away", "SYN Y", "--kickoff", "2031-03-01T20:00Z"))
        self.cli("add-prediction", "--fixture", str(fid), "--market", "OU", "--selection", "OVER", "--line", "2.5", "--prob", "0.55", "--model", "SYN-poisson:1.0")
        self.cli("add-odds", "--fixture", str(fid), "--market", "OU", "--selection", "OVER", "--line", "2.5", "--bookmaker", "SYN-BookA", "--odds", "2.1")
        self.cli("add-report", "--role", "match_intelligence", "--fixture", str(fid), "--content", "SYNTHETIC news")
        rid = self.cli("recommend", "--fixture", str(fid), "--market", "OU", "--selection", "OVER", "--line", "2.5", "--bookmaker", "SYN-BookA", "--odds", "2.1", "--stake", "1", "--prob", "0.55").strip()
        self.assertIn("paper trade", self.cli("approve", rid, "--notes", "SYNTHETIC ok"))
        self.cli("mark-closing", str(fid)); self.cli("add-result", "--fixture", str(fid), "--home-goals", "2", "--away-goals", "2")
        self.assertIn("WIN", self.cli("settle"))
        out = self.cli("metrics", "--save"); self.assertIn("Calibration", out); self.assertIn("by bookmaker", out)
        rep = os.path.join(self.d, "wk.md"); self.cli("weekly-report", "--week-ending", "2026-10-03", "--out", rep)
        txt = open(rep).read()
        for h in ("What is working", "What is not working", "Biggest weaknesses", "Investigations in progress", "out-of-sample improvement"):
            self.assertIn(h, txt)
        ex = os.path.join(self.d, "export"); self.cli("export", "--out", ex)
        for tab in ("fixtures", "predictions", "odds", "reports", "recommendations", "results", "paper_trades", "model_versions", "audit_log", "metrics"):
            with open(os.path.join(ex, f"{tab}.csv")) as f: self.assertGreater(len(list(csv.reader(f))), 1, tab)
        self.assertIn("INSUFFICIENT SAMPLE", self.cli("compare-models", "--baseline", "SYN-poisson:1.0", "--candidate", "SYN-poisson:1.1"))

class ModelComparison(unittest.TestCase):
    def test_detects_real_improvement_and_respects_oos(self):
        import random; rng = random.Random(1)
        c = fsys.init_db(os.path.join(tempfile.mkdtemp(), "cmp_SYNTHETIC.db"))
        b = fsys.add_model(c, "SYN-base", "1"); k = fsys.add_model(c, "SYN-cand", "1", trained_until="2030-02-01")
        for i in range(150):
            ko = f"2030-{1 + i // 28:02d}-{1 + i % 28:02d}T15:00Z"
            f = fsys.add_fixture(c, "Europa League", f"SYN H{i}", f"SYN A{i}", ko)
            yes = rng.random() < 0.5
            for s, pb in (("YES", 0.5), ("NO", 0.5)):
                fsys.add_prediction(c, f, "BTTS", s, None, pb, b, at="2029-12-01")
                good = 0.7 if (s == "YES") == yes else 0.3
                fsys.add_prediction(c, f, "BTTS", s, None, good, k, at="2029-12-01")
            fsys.add_result(c, f, 1 if yes else 0, 1)
        r = fsys.compare_models(c, b, k)
        self.assertEqual(r["oos_start"], "2030-02-01T00:00:00Z")      # only fixtures after candidate's training cut-off
        self.assertEqual(r["n_fixtures"], 150 - 28)
        self.assertIn("BETTER", r["verdict"])
        self.assertIn("INSUFFICIENT", fsys.compare_models(c, b, k, min_n=500)["verdict"])

if __name__ == "__main__":
    unittest.main()
