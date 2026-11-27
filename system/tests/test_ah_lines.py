"""AH line-comparison workflow tests. All data here is SYNTHETIC. Run: python3 -m unittest discover -s tests -v"""
import csv, json, os, sqlite3, subprocess, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import fsys, ahline


class FairLineMaths(unittest.TestCase):
    def test_symmetric_match_is_level(self):
        fl = ahline.fair_line_from_lambdas(1.3, 1.3, 0.0)
        self.assertEqual(fl["line"], 0.0); self.assertAlmostEqual(fl["home_price"], 2.0, places=6)

    def test_strong_home_gives_goals_and_monotone(self):
        fl = ahline.fair_line_from_lambdas(2.6, 0.7, -0.05)
        self.assertLessEqual(fl["line"], -1.25)
        M = ahline.dc_matrix(2.6, 0.7, -0.05)
        evs = [ahline.expected_return(M, l) for l in ahline.LINE_GRID]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(evs, evs[1:])))   # EV rises as home gets more start
        # chosen line minimises |EV at evens| over the grid
        self.assertAlmostEqual(abs(fl["ev_at_evens"]), min(abs(e) for e in evs))

    def test_quarter_line_is_average_of_halves(self):
        M = ahline.dc_matrix(1.7, 1.1, -0.04)
        q = ahline.expected_return(M, -0.75, 2.1)
        self.assertAlmostEqual(q, (ahline.expected_return(M, -0.5, 2.1) + ahline.expected_return(M, -1.0, 2.1)) / 2)
        self.assertAlmostEqual(ahline.expected_return(M, -0.75, ahline.fair_price(M, -0.75)), 0.0, places=9)
        self.assertAlmostEqual(ahline.cover_prob(M, -0.5), ahline.outcome_probs(M, -0.5)["WIN"])   # half line: no push

    def test_outcomes_match_fsys_settlement(self):
        for hg in range(5):
            for ag in range(5):
                for l in [x / 4 for x in range(-10, 11)]:
                    self.assertEqual(ahline.ah_outcome(hg, ag, l), fsys.settle_outcome("AH", "HOME", l, hg, ag))
                    self.assertEqual(ahline.ah_outcome(hg, ag, l, "AWAY"), fsys.settle_outcome("AH", "AWAY", -l, hg, ag))

    def test_implied_and_flags(self):
        p, m = ahline.implied_home_prob(2.0, 2.04, 2.0, None); self.assertAlmostEqual(p, 0.5); self.assertEqual(m, "margin_free_back_home_away")
        p, m = ahline.implied_home_prob(2.0, 2.2); self.assertAlmostEqual(p, 2 / 4.2)
        self.assertEqual([ahline.flag_for_gap(g) for g in (0, 0.25, -0.25, 0.5, -0.75)], ["", "WATCH", "WATCH", "FLAG", "FLAG"])


class AHDB(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.db = os.path.join(self.d, "ah_SYNTHETIC.db"); self.con = fsys.init_db(self.db)
        self.m = fsys.add_model(self.con, "SYN", "1"); self.m2 = fsys.add_model(self.con, "SYN", "2")
        self.f = fsys.add_fixture(self.con, "Premier League", "SYN Home", "SYN Away", "2030-01-01T15:00Z")
        self.g = fsys.add_fixture(self.con, "La Liga", "SYN H2", "SYN A2", "2030-01-02T15:00Z")

    def add(self, fid, snap, bf_line, **kw):
        kw.setdefault("captured_at", "2030-01-01T09:00Z" if snap == "morning" else "2030-01-01T14:55Z")
        return fsys.add_ah_line(self.con, fid, self.m, snap, bf_line, kw.pop("captured_at"), "SYNTHETIC", **kw)

    def test_compute_from_lambdas_and_immutable(self):
        rid = self.add(self.f, "morning", -0.25, lh=1.82, la=1.17, rho=-0.04, bf_back_home=2.17, bf_lay_home=2.19,
                       bf_liquidity_gbp=290, stake_gbp=10, stake_selection="HOME", specialist_confidence="med")
        r = self.con.execute("SELECT * FROM ah_lines WHERE id=?", (rid,)).fetchone()
        M = ahline.dc_matrix(1.82, 1.17, -0.04)
        self.assertEqual(r["model_line"], ahline.fair_line(M)["line"]); self.assertEqual(r["gap_goals"], r["model_line"] + 0.25)
        self.assertAlmostEqual(r["model_cover_prob_at_bf"], ahline.cover_prob(M, -0.25))
        self.assertAlmostEqual(r["bf_implied_prob"], 2 / (2.17 + 2.19)); self.assertEqual(r["stake_odds"], 2.17)
        self.assertAlmostEqual(r["stake_ev_pct"], 100 * ahline.expected_return(M, -0.25, 2.17, 0.05))
        self.assertAlmostEqual(r["stake_ev_gbp"], 10 * r["stake_ev_pct"] / 100)
        for sql in (f"UPDATE ah_lines SET model_line=0 WHERE id={rid}", f"DELETE FROM ah_lines WHERE id={rid}"):
            with self.assertRaises(sqlite3.IntegrityError): self.con.execute(sql)
        a = self.con.execute("SELECT * FROM audit_log WHERE entity='ah_lines' AND action='INSERT'").fetchone()
        self.assertEqual(json.loads(a["after_json"])["bf_line"], -0.25)

    def test_validation(self):
        with self.assertRaises(ValueError): self.add(self.f, "morning", -0.3, model_line=0)
        with self.assertRaises(ValueError): self.add(self.f, "noon", 0, model_line=0)
        with self.assertRaises(ValueError): self.add(self.f, "morning", 0)                       # no model side
        with self.assertRaises(ValueError): self.add(self.f, "morning", 0, model_line=0.5, lh=1.3, la=1.3)   # disagrees
        with self.assertRaises(ValueError): fsys.add_ah_line(self.con, self.f, self.m, "morning", 0, "2030-01-01", "", model_line=0)
        self.add(self.f, "morning", 0, model_line=0)
        with self.assertRaises(sqlite3.IntegrityError): self.add(self.f, "morning", 0, model_line=0)  # duplicate snapshot

    def test_report_flags_outcomes_and_export(self):
        self.add(self.f, "morning", -0.25, model_line=-0.75, bf_back_home=2.1, bf_back_away=1.8)
        self.add(self.f, "close", -0.5, model_line=-0.75, bf_back_home=1.95, bf_back_away=1.95)
        self.add(self.g, "morning", 0.5, model_line=0.25)
        md, rows = fsys.ah_report(self.con)
        self.assertEqual(sorted(r["flag"] for r in rows), ["FLAG", "WATCH", "WATCH"])
        self.assertIn("FLAG", md)
        fsys.add_result(self.con, self.f, 1, 0)
        rows = {(r["fixture_id"], r["snapshot"]): r for r in fsys.load_ah_rows(self.con)}
        self.assertEqual(rows[(self.f, "close")]["model_line_outcome"], "HALF_WIN")
        self.assertEqual(rows[(self.f, "close")]["betfair_line_outcome"], "WIN")
        self.assertEqual(rows[(self.f, "close")]["home_goal_diff"], 1)
        fsys.add_context(self.con, "injury", "SYN striker out", "confirmed", "SYNTHETIC", "2030-01-01T08:00Z", self.f, "SYN Home", "+0.25 to away")
        out = os.path.join(self.d, "exp"); w = fsys.export_csv(self.con, out)
        self.assertEqual(w["ah_lines"], 3); self.assertEqual(w["context"], 1)
        with open(os.path.join(out, "ah_lines.csv")) as fh:
            rd = csv.DictReader(fh); self.assertEqual(rd.fieldnames, fsys.AH_SHEET_COLS); got = list(rd)
        self.assertEqual({r["result_score"] for r in got if r["fixture_id"] == str(self.f)}, {"1-0"})
        with open(os.path.join(out, "context.csv")) as fh:
            self.assertEqual(next(csv.reader(fh)), ["note_id", "fixture_id", "team", "category", "note", "confirmed_or_speculative",
                                                    "expected_line_impact", "source", "captured_at_utc"])
        man = json.load(open(os.path.join(out, "_manifest.json")))
        self.assertEqual(man["sheet_tab_names"]["ah_lines"], "AH Lines"); self.assertEqual(man["sheet_tab_names"]["context"], "Context")

    def test_context_immutable_and_validated(self):
        cid = fsys.add_context(self.con, "lineup", "SYN keeper doubtful", "speculative", "SYNTHETIC", fixture_id=self.f)
        with self.assertRaises(ValueError): fsys.add_context(self.con, "x", "y", "maybe", "SYNTHETIC")
        with self.assertRaises(ValueError): fsys.add_context(self.con, "x", "y", "confirmed", "")
        for sql in (f"UPDATE context_notes SET note='z' WHERE id={cid}", f"DELETE FROM context_notes WHERE id={cid}"):
            with self.assertRaises(sqlite3.IntegrityError): self.con.execute(sql)

    def test_review(self):
        # 3 settled fixtures; model always 0.5 more home-friendly than Betfair close
        fx = [self.f, self.g] + [fsys.add_fixture(self.con, "Premier League", "SYN Home", f"SYN X{i}", f"2030-02-0{i}T15:00Z") for i in (1, 2)]
        for i, fid in enumerate(fx):
            fsys.add_ah_line(self.con, fid, self.m, "morning", 0.0, f"2030-0{1 + (i > 1)}-0{i + 1}T09:00Z", "SYNTHETIC", model_line=-0.5,
                             bf_back_home=2.0, bf_back_away=1.9)
            fsys.add_ah_line(self.con, fid, self.m, "close", -0.25 if i % 2 == 0 else 0.25, f"2030-0{1 + (i > 1)}-0{i + 1}T14:00Z",
                             "SYNTHETIC", model_line=-0.5)
            fsys.add_result(self.con, fid, 1 + (i % 2 == 0), 1)
        fsys.add_ah_line(self.con, fx[0], self.m2, "close", 0.0, "2030-01-01T14:00Z", "SYNTHETIC", model_line=0.0)
        rv = fsys.ah_review(self.con, model=self.m)
        M = rv["models"]["SYN:1"]
        self.assertEqual(M["overall"]["n"], 4); self.assertAlmostEqual(M["overall"]["mean"], -0.5)
        self.assertAlmostEqual(M["overall"]["mae"], 0.5); self.assertIn("VERY SMALL", M["overall"]["flag"])
        self.assertEqual(M["by"]["team"]["SYN Home"]["n"], 3); self.assertAlmostEqual(M["by"]["team"]["SYN Away"]["mean"], 0.25)
        self.assertEqual(M["flagged"]["n"], 4)       # morning gap -0.5 everywhere -> back HOME at 0.0
        self.assertEqual(M["flagged"]["outcomes"], {"WIN": 2, "PUSH": 2}); self.assertAlmostEqual(M["flagged"]["mean_return_at_bf_back_after_comm"], 0.475)
        self.assertEqual(M["line_movement"]["toward_model"], 2); self.assertEqual(M["line_movement"]["away_from_model"], 2)
        self.assertNotIn("SYN:2", rv["models"])
        self.assertIn("bias by home_fav_dog", fsys.ah_review_markdown(rv))

    def test_cli(self):
        run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "fsys.py"), "--db", self.db, *a], capture_output=True, text=True)
        r = run("add-ah-line", "--fixture", str(self.f), "--model", "SYN:1", "--snapshot", "morning", "--bf-line", "-0.25",
                "--captured-at", "2030-01-01T09:00Z", "--source", "SYNTHETIC", "--lh", "1.6", "--la", "1.2", "--rho", "-0.05",
                "--bf-back-home", "2.17", "--bf-lay-home", "2.19", "--bf-liquidity", "290")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = run("add-context", "--fixture", str(self.f), "--team", "SYN Home", "--category", "injury", "--note", "SYN CB out",
                "--status", "confirmed", "--source", "SYNTHETIC"); self.assertEqual(r.returncode, 0, r.stderr)
        r = run("ah-report", "--date", "2030-01-01"); self.assertEqual(r.returncode, 0, r.stderr); self.assertIn("SYN Home v SYN Away", r.stdout)
        r = run("ah-review"); self.assertEqual(r.returncode, 0, r.stderr); self.assertIn("no settled fixtures", r.stdout)


if __name__ == "__main__":
    unittest.main()
