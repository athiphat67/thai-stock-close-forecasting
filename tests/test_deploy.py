"""Checks on the deploy path that need no licensed data. Run: python -m unittest discover -s tests"""
import ast
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V9 = ROOT / "src/task3/deployment/v9"
sys.path.insert(0, str(V9))
import demo  # noqa: E402
import live  # noqa: E402
import predict as P  # noqa: E402


class Deploy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.inputs = Path(cls.tmp.name)
        cls.cal = demo.write_inputs(cls.inputs)
        cls.tabs = demo.tables(cls.inputs)
        cls.split = cls.cal[int(len(cls.cal) * 0.7)]
        P._MODELS = demo.fit(cls.tabs, cls.split)

    @classmethod
    def tearDownClass(cls):
        P._MODELS = None
        cls.tmp.cleanup()

    def test_finds_planted_signal(self):
        for rnd, s in demo.skill(self.tabs, self.split).items():
            self.assertGreater(s, 5, rnd)

    def test_rows_after_the_cutoff_change_nothing(self):
        day = self.cal[-2]
        with tempfile.TemporaryDirectory() as d:
            for name, col in (("daily", "trade_date"), ("bars_1m", "bar_end"), ("yahoo", "date")):
                t = pd.read_csv(self.inputs / f"{name}.csv")
                when = pd.to_datetime(t[col].str[:10]).dt.date
                late = when > day
                if name == "daily":
                    late |= when == day                                  # official close: known after 16:40
                if name == "bars_1m":
                    late |= (when == day) & (t[col].str[11:16] > "13:00")
                self.assertTrue(late.any())
                t.loc[late, ["open", "close"]] *= [3, 5]                  # absurd future values; two factors so ratios move too
                t.to_csv(Path(d) / f"{name}.csv", index=False)
            for rnd in ("morning", "afternoon"):
                for sym in ("KBANK", "ADVANC"):
                    for clean, spoiled in zip(live.features(self.inputs, sym, day, rnd), live.features(Path(d), sym, day, rnd)):
                        self.assertEqual(clean.keys(), spoiled.keys())
                        for k in clean:   # not exact: summation order differs by about 1e-16 on Linux
                            self.assertAlmostEqual(clean[k], spoiled[k], places=12, msg=f"{rnd} {sym} {k}")

    def test_live_features_match_training_table(self):
        day = self.cal[-1]
        for rnd in ("morning", "afternoon"):
            feats, _ = live.features(self.inputs, "KBANK", day, rnd)
            t = self.tabs[rnd]
            row = t[t["stock"] == "KBANK"].loc[day]
            for k, v in feats.items():
                self.assertAlmostEqual(v, row[k], places=12, msg=f"{rnd} {k}")

    def test_vendored_features_are_the_locked_code(self):
        def parts(path):
            src = path.read_text()
            return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
        locked, vendored = parts(ROOT / "src/task3/versions9/features.py"), parts(V9 / "v9_features.py")
        self.assertIn("build", vendored)
        for name, code in vendored.items():
            self.assertEqual(code, locked[name], name)

    def test_tick_rounding(self):
        for raw, want in {24.94: 24.9, 99.9: 100.0, 158.74: 158.5, 199.76: 200.0, 338.5: 339.0, 401.0: 402.0}.items():
            self.assertEqual(P.to_tick(raw), want)


if __name__ == "__main__":
    unittest.main()
