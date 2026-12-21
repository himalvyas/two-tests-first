import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from math import ceil
from statistics import fmean
import unittest
from xml.etree import ElementTree

import evaluate as ev


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.extra = ev.load()
        cls.primary = [r for r in cls.rows if r.cohort == "primary"]

    def test_held_out_scores(self):
        for cohort, edits, hits, rates, interval, wins in [
            ("primary", 728, [505, 536, 529, 529, 550], [68.73, 72.45, 75.49], [-5.69, -0.12], 1),
            ("follow-up", 665, [454, 467, 466, 468, 479], [64.39, 66.45, 68.86], [-5.63, 0.44], 2),
        ]:
            rows = [r for r in self.rows if r.cohort == cohort]
            s = ev.summary(rows)
            self.assertEqual(s["changes"], edits)
            fields = ["base8", "tuned41", "tuned137", "tuned509", "cpu"]
            self.assertEqual([sum(getattr(r, k) for r in rows) for k in fields], hits)
            self.assertEqual([round(s[k] * 100, 2) for k in ["base8", "tuned", "cpu"]], rates)
            self.assertEqual([round(v, 2) for v in s["bootstrap_pp"]], interval)
            self.assertEqual(s["wins"], wins)
            self.assertLess(s["leave_one_out_pp"][1], 0)

    def test_exact_bootstrap_matches_brute_force(self):
        changes = [-0.3, -0.1, 0.02, 0.4]
        full = sorted(fmean(v) for v in product(changes, repeat=4))
        expected = [full[ceil(len(full) * p) - 1] for p in (0.025, 0.975)]
        for got, want in zip(ev.exact_interval(changes), expected):
            self.assertAlmostEqual(got, want)

    def test_training_and_size_are_different_comparisons(self):
        s = ev.summary(self.primary)
        self.assertEqual(s["gain_wins"], 5)
        self.assertAlmostEqual(s["gain_pp"], 3.72, places=2)
        self.assertEqual([round(v, 2) for v in s["gain_bootstrap_pp"]], [0.85, 6.42])
        self.assertEqual(s["sign_flip_p"], 6 / 64)
        vs14 = ev.contrast([(r.tuned - self.extra[r.project]["base14"]) / r.changes
                            for r in self.primary])
        self.assertAlmostEqual(vs14["gap_pp"], 3.14, places=2)
        self.assertEqual([round(v, 2) for v in vs14["bootstrap_pp"]], [2.23, 4.27])

    def test_plot_matches_project_contrasts(self):
        plot = ElementTree.parse(ev.ROOT / "docs" / "comparisons.svg")
        for name in ("base8", "base14", "original_order", "cpu"):
            effects = []
            for r in self.primary:
                hits = getattr(r, name) if name in ("base8", "cpu") else self.extra[r.project][name]
                effects.append((r.tuned - hits) / r.changes)
            c = ev.contrast(effects)
            dot = plot.find(f".//*[@id='{name}-estimate']")
            line = plot.find(f".//*[@id='{name}']")
            positions = [dot.get("cx"), line.get("x1"), line.get("x2")]
            for x, points in zip(positions, [c["gap_pp"], *c["bootstrap_pp"]]):
                self.assertAlmostEqual(float(x), 565 + 35 * points, places=2)

    def test_sign_flip_counts_ties_and_preserves_pairs(self):
        self.assertEqual(ev.contrast([0, 0, 0])["sign_flip_p"], 1)
        self.assertEqual(ev.contrast([1, 1, 1])["sign_flip_p"], 2 / 8)
        self.assertEqual(ev.contrast([.25, -.25])["sign_flip_p"], 1)

    def test_misses_remain_in_denominator(self):
        self.assertEqual(sum(r.changes - r.detectable for r in self.primary), 131)
        self.assertEqual(sum(d["wider_failures"] for d in self.extra.values()), 612)

    def test_reject_impossible_counts(self):
        for bad in [dict(changes=0), dict(cpu=300), dict(tuned41=-1), dict(detectable=2)]:
            with self.assertRaises(ValueError):
                replace(self.primary[0], **bad)

    def test_timing(self):
        s = ev.timing(self.primary, self.extra, .05, 60, 296.75)
        self.assertEqual(s["wider_failures"], 612)
        self.assertAlmostEqual(s["ideal_gain_pp"], 7.91, places=2)
        self.assertAlmostEqual(s["seed41_gain_pp"], -2.47, places=2)
        self.assertAlmostEqual(s["ideal_ceiling_ms"], 237.395, places=3)
        self.assertAlmostEqual(s["seed41_net_min_per_1000"], -6.18, places=2)
        self.assertLess(s["ideal_net_min_per_1000"], 0)
        self.assertGreater(ev.timing(self.primary, self.extra, .05, 60, 100)["ideal_net_min_per_1000"], 0)
        replay = ev.timing(self.primary, self.extra, .05, 60, 281.28)
        self.assertAlmostEqual(replay["seed41_net_min_per_1000"], -5.92, places=2)

    def test_zero_prevalence_and_invalid_inputs(self):
        s = ev.timing(self.primary, self.extra, 0, 60, 60)
        self.assertEqual(s["seed41_net_min_per_1000"], -1)
        for values in [(1.1, 60, 20), (.05, -60, 20), (.05, 60, float("nan"))]:
            with self.assertRaises(ValueError):
                ev.timing(self.primary, self.extra, *values)

    def test_offline_demo_uses_same_rows(self):
        html = (ev.ROOT / "index.html").read_text(encoding="utf-8")
        raw = html.split('id="data">')[1].split("</script>")[0]
        self.assertEqual(json.loads(raw), ev.snapshot(self.rows, self.extra))

    def test_command_line_report(self):
        run = subprocess.run([sys.executable, "-B", str(ev.ROOT / "evaluate.py")],
                             check=True, capture_output=True, text=True)
        self.assertIn("237.395 ms", run.stdout)


if __name__ == "__main__":
    unittest.main()
