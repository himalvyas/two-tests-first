"""Checks on the analysis itself: known results, statistics and input validation."""
from dataclasses import replace
from itertools import combinations, product
import json
from math import ceil, gamma, pi, sqrt
from pathlib import Path
import random
import shutil
from statistics import fmean, stdev
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate as ev


def rounded(values, places=2):
    return [round(v, places) for v in values]


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ev.load()
        cls.result = ev.report(cls.rows)

    def test_totals(self):
        for name, projects, changes, catchable in [
                ("primary", 6, 728, 597), ("follow-up", 8, 665, 535), ("all", 14, 1393, 1132)]:
            s = self.result[name]
            self.assertEqual((s["projects"], s["changes"], s["catchable"]), (projects, changes, catchable))

    def test_scores(self):
        want = {
            "primary": dict(boosted_tree=(77.25, 35), original_order=(75.15, 46), cpu=(75.49, 47),
                            tuned=(72.45, 65.67), base14=(69.31, 86), base8=(68.73, 92)),
            "follow-up": dict(cpu=(68.86, 56), tuned=(66.45, 68), base8=(64.39, 81)),
            "all": dict(cpu=(71.70, 103), tuned=(69.02, 133.67), base8=(66.25, 173)),
        }
        for name, expected in want.items():
            got = {k: (round(v["hit2"], 2), round(v["missed"], 2))
                   for k, v in self.result[name]["scores"].items()}
            self.assertEqual(got, expected)

    def test_contrasts(self):
        for name, key, gap, t, bootstrap, wins, p in [
            ("primary", "base8", 3.72, [-.27, 7.70], [.85, 6.42], 5, 4 / 64),
            ("primary", "base14", 3.14, [1.63, 4.64], [2.23, 4.27], 6, 2 / 64),
            ("primary", "original_order", -2.70, [-4.81, -.60], [-4.05, -1.15], 1, 4 / 64),
            ("primary", "cpu", -3.04, [-7.08, 1.00], [-5.69, -.12], 1, 6 / 64),
            ("follow-up", "base8", 2.05, [-.08, 4.19], [.55, 3.84], 6, 10 / 256),
            ("follow-up", "cpu", -2.41, [-6.34, 1.52], [-5.63, .44], 2, 46 / 256),
        ]:
            with self.subTest(sample=name, versus=key):
                c = self.result[name]["tuned_minus"][key]
                self.assertAlmostEqual(c["gap"], gap, places=2)
                self.assertEqual(rounded(c["t"]), t)
                self.assertEqual(rounded(c["bootstrap"]), bootstrap)
                self.assertEqual((c["wins"], c["sign_flip_p"]), (wins, p))

    def test_primary_only_selectors_are_not_compared_elsewhere(self):
        for name in ("follow-up", "all"):
            self.assertEqual(set(self.result[name]["scores"]), {"cpu", "tuned", "base8"})

    def test_timing_against_each_reference(self):
        primary = ev.sample(self.rows, "primary")
        order = ev.timing(primary)["options"]
        cpu = ev.timing(primary, "cpu")["options"]
        self.assertAlmostEqual(order["detectable"]["break_even_ms"], 253.14, places=1)
        self.assertAlmostEqual(cpu["detectable"]["break_even_ms"], 237.395, places=3)
        self.assertAlmostEqual(cpu["tuned41"]["net_min_per_1000"], -6.18, places=2)
        self.assertAlmostEqual(ev.timing(primary, "cpu", delay_ms=281.28)["options"]["tuned41"]
                               ["net_min_per_1000"], -5.92, places=2)
        self.assertNotIn("cpu", cpu)
        for options in (order, cpu):
            self.assertLess(options["tuned41"]["gain"], 0)
        free = ev.timing(primary, prevalence=1, lead_s=600, delay_ms=0)["options"]
        self.assertLess(free["tuned41"]["net_min_per_1000"], 0)
        self.assertEqual(ev.timing(primary, prevalence=0, delay_ms=60)["options"]["cpu"]
                         ["net_min_per_1000"], -1)
        for bad in [(1.1, 60, 20), (.05, -60, 20), (.05, 60, float("nan"))]:
            with self.assertRaises(ValueError):
                ev.timing(primary, "cpu", *bad)


class Statistics(unittest.TestCase):
    def test_bootstrap_matches_brute_force(self):
        effects = [-0.3, -0.1, 0.02, 0.4]
        every = sorted(fmean(v) for v in product(effects, repeat=4))
        want = [every[ceil(len(every) * p) - 1] for p in (0.025, 0.975)]
        for got, expected in zip(ev.exact_bootstrap(effects), want):
            self.assertAlmostEqual(got, expected)

    def test_t_table_matches_the_distribution(self):
        for df, critical in ev.T95.items():
            scale = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2))
            density = lambda x: scale * (1 + x * x / df) ** (-(df + 1) / 2)
            n = 2000
            h = critical / n
            area = h / 3 * sum((1 if i in (0, n) else 4 if i % 2 else 2) * density(i * h)
                               for i in range(n + 1))
            self.assertAlmostEqual(area, 0.475, places=6)

    def test_sign_flip_counts_ties(self):
        row = ev.load()[0]

        def p(*gaps):
            rows = [replace(row, project=str(i), changes=100, wider_failures=100, detectable=100,
                            base8=50 + g, cpu=50) for i, g in enumerate(gaps)]
            return ev.contrast(rows, "base8", "cpu")["sign_flip_p"]
        self.assertEqual(p(0, 0, 0), 1)
        self.assertEqual(p(10, 10, 10), 2 / 8)
        self.assertEqual(p(25, -25, 0), 1)

    def test_random_pair_matches_enumeration(self):
        for detectors in range(9):
            pairs = list(combinations(range(8), 2))
            hits = sum(min(pair) < detectors for pair in pairs)
            self.assertAlmostEqual(ev.random_pair(detectors), hits / len(pairs))

    def test_bootstrap_is_too_narrow_with_six_projects(self):
        """Supports the coverage figure quoted in docs/method.md."""
        rng = random.Random(1)
        trials, boot, t = 1000, 0, 0
        for _ in range(trials):
            x = [rng.gauss(0, 1) for _ in range(6)]
            low, high = ev.exact_bootstrap(x)
            boot += low <= 0 <= high
            t += abs(fmean(x)) <= ev.T95[5] * stdev(x) / sqrt(6)
        self.assertAlmostEqual(boot / trials, 0.86, delta=0.03)
        self.assertAlmostEqual(t / trials, 0.95, delta=0.02)


class Inputs(unittest.TestCase):
    def test_reject_impossible_counts(self):
        row = ev.load()[0]
        for bad in [dict(changes=0), dict(cpu=300), dict(tuned41=-1), dict(detectable=2),
                    dict(wider_failures=82), dict(wider_failures=97), dict(base14=84),
                    dict(original_order=-1), dict(boosted_tree=None), dict(cohort="other"),
                    dict(cohort="follow-up"), dict(project="")]:
            with self.subTest(bad), self.assertRaises(ValueError):
                replace(row, **bad)

    def test_reject_broken_files(self):
        edits = {
            "duplicate project": ("results.csv", lambda s: s + s.splitlines()[1] + "\n"),
            "unknown project": ("decision.csv", lambda s: s.replace("isodate", "other")),
            "missing primary row": ("decision.csv", lambda s: s.replace("wcwidth,24,18,21,22\n", "")),
            "no rows": ("results.csv", lambda s: s.splitlines()[0] + "\n"),
        }
        for name, (file, edit) in edits.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "data"
                shutil.copytree(ev.ROOT / "data", folder)
                before = (folder / file).read_text(encoding="utf-8")
                (folder / file).write_text(edit(before), encoding="utf-8")
                self.assertNotEqual(before, (folder / file).read_text(encoding="utf-8"))
                with self.assertRaises(ValueError):
                    ev.load(folder)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(ev.ROOT / "evaluate.py"), *args],
                              capture_output=True, text=True)

    def test_report_shows_each_selector_with_its_own_numbers(self):
        run = self.run_cli()
        self.assertEqual(run.returncode, 0, run.stderr)
        primary = run.stdout.split("Eight follow-up")[0]
        scores = ev.report(ev.load())["primary"]["scores"]
        for key, name in ev.SELECTORS.items():
            line = next(x for x in primary.splitlines() if x.strip().startswith(name))
            self.assertIn(f"{scores[key]['hit2']:.2f}%", line)

    def test_json_and_options(self):
        got = json.loads(self.run_cli("--json", "--replace", "cpu", "--delay", "100").stdout)
        self.assertEqual(got["scenario"]["reference"], "cpu")
        self.assertEqual(got["scenario"]["delay_ms"], 100)

    def test_bad_scenario_is_explained(self):
        run = self.run_cli("--prevalence", "5")
        self.assertEqual(run.returncode, 2)
        self.assertIn("prevalence in [0, 1]", run.stderr)


if __name__ == "__main__":
    unittest.main()
