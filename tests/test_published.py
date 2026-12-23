"""Checks on what readers see: quoted figures, charts, tables and the page's arithmetic."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build
import evaluate as ev

# Facts reported by the study that the CSVs cannot reproduce.
STUDY_FACTS = {"296.75", "281.28", "72.30", "75.19"}


def read(path):
    return (ev.ROOT / path).read_text(encoding="utf-8")


def prose(path):
    """Text a reader sees, on one line, without generated blocks, markup or link targets."""
    text = read(path)
    text = re.sub(r"<!-- generated:.*?<!-- /generated -->", " ", text, flags=re.S)
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.S)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = " ".join([*re.findall(r'alt="([^"]*)"', text), re.sub(r"<[^>]*>", " ", text)])
    return re.sub(r"\s+", " ", text.replace("**", "").replace("*", ""))


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ev.load()
        cls.primary = ev.sample(cls.rows, "primary")
        cls.result = ev.report(cls.rows)

    def test_generated_files_are_current(self):
        for path, content in build.outputs().items():
            with self.subTest(path):
                self.assertEqual(read(path), content)

    def test_quoted_claims(self):
        p, both = self.result["primary"], self.result["all"]
        s = build.signed
        missed = {k: f"{v['missed']:.0f}" for k, v in p["scores"].items()}
        tuning, order = p["tuned_minus"]["base8"], p["tuned_minus"]["original_order"]
        versus_order = self.result["scenario"]["options"]
        cpu_order = ev.contrast(self.primary, "cpu", "original_order")
        trees_order = ev.contrast(self.primary, "boosted_tree", "original_order")
        perfect_cpu = ev.timing(self.primary, "cpu")["options"]["detectable"]
        none = p["changes"] - p["catchable"]
        wider = sum(r.wider_failures for r in self.primary)

        def lead(option):
            return f"{60 * ev.MEASURED_DELAY_MS / option['break_even_ms']:.0f}"

        def between(pair):
            return f"{s(min(pair, key=abs))} and {s(max(pair, key=abs))}"
        contestable = p["catchable"] - 183
        bounds = [100 * (183 + contestable * ev.random_pair(d)) / p["changes"] for d in (1, 6)]
        self.assertEqual(none, 131)
        claims = {
            "README.md": [
                f"Across {p['changes']} controlled Python edits in six held-out projects",
                f"missed from {missed['base8']} to about {missed['tuned']} on average across three training runs.",
                f"with no model at all, missed {missed['original_order']}.",
                f"boosted trees {missed['boosted_tree']}, original order {missed['original_order']}, "
                f"CPU ranker {missed['cpu']}. With one: tuned 8B {missed['tuned']}, "
                f"untuned 14B {missed['base14']}, untuned 8B {missed['base8']}.",
                f"out of {p['catchable']} catchable",
                f"beat the untuned 8B by {tuning['gap']:.2f} points on the six",
                f"won on {both['tuned_minus']['base8']['wins']} of 14, by "
                f"{both['tuned_minus']['base8']['gap']:.2f} points on average "
                f"(95% interval {build.span(both['tuned_minus']['base8']['t'])})",
                f"finished {-order['gap']:.2f} points behind the original order",
                f"by {-both['tuned_minus']['cpu']['gap']:.2f} points across all 14",
                f"justify a wait of {versus_order['detectable']['break_even_ms']:.0f} ms",
                f"added about {ev.MEASURED_DELAY_MS:.0f} ms",
                f"just includes zero ({build.span(tuning['t'])})",
            ],
            "docs/method.md": [
                f"Of {p['changes']} primary edits: - {none} had no detector",
                f"- {contestable} remained",
                f"One detector gives {100 * ev.random_pair(1):.1f}%, two give "
                f"{100 * ev.random_pair(2):.1f}% and three give {100 * ev.random_pair(3):.1f}%",
                f"anywhere from {bounds[0]:.1f}% to {bounds[1]:.1f}%",
                f"CPU ranker finished {cpu_order['gap']:.2f} points ahead, with an interval of "
                f"{build.span(cpu_order['t'])}",
                f"Boosted trees finished {trees_order['gap']:.2f} points ahead ({build.span(trees_order['t'])})",
                f"cannot go below {2 / 2**6:.3f}.",
                f"primary tuning gain at {build.span(tuning['bootstrap'])}",
                f"tuning gain between {between(tuning['leave_one_out'])} points",
                f"original order between {s(order['leave_one_out'][0])} and {s(order['leave_one_out'][1])}",
                f"{wider} had a known failure somewhere in the wider test slice, and {p['catchable']}",
                f"The other {wider - p['catchable']} need better retrieval",
                f"original order at about {lead(versus_order['detectable'])} useful seconds per warning, "
                f"or against the CPU ranker at about {lead(perfect_cpu)}.",
                f"takes about {ev.projects_needed(trees_order['spread'], 2)} projects",
                f"It takes about {ev.projects_needed(tuning['spread'], 2)} at",
            ],
            "index.html": [
                f"Of the {p['changes']} primary edits, {none} had no test that would notice and 183 had "
                f"at least seven. Only the remaining {contestable}",
                f"{both['changes']:,} controlled edits in {both['projects']} Python projects",
            ],
        }
        for path, sentences in claims.items():
            text = prose(path)
            for sentence in sentences:
                with self.subTest(path, claim=sentence):
                    self.assertIn(sentence, text)
        for path, sentences in claims.items():
            quoted = set(re.findall(r"\d+\.\d+", " ".join(sentences))) | STUDY_FACTS
            with self.subTest(path, check="every decimal is checked or a listed study fact"):
                self.assertEqual(set(re.findall(r"\d+\.\d+", prose(path))) - quoted - {"3.11"}, set())

    def test_charts_match_the_results(self):
        for theme in build.THEMES:
            bars = ElementTree.fromstring(read(f"docs/missed-{theme}.svg"))
            widths = {e.get("data-key"): float(e.get("data-width")) for e in bars.iter() if e.get("data-key")}
            missed = {k: v["missed"] for k, v in self.result["primary"]["scores"].items()}
            self.assertEqual(set(widths), set(missed))
            for key in missed:
                self.assertAlmostEqual(widths[key] / widths["base8"], missed[key] / missed["base8"], places=3)
            gaps = ElementTree.fromstring(read(f"docs/comparisons-{theme}.svg"))
            for name, key, _, c in build.gap_rows(self.result):
                line = gaps.find(f".//*[@id='{name}-{key}']")
                dot = gaps.find(f".//*[@id='{name}-{key}-gap']")
                drawn = [float(v) for v in (dot.get("cx"), line.get("x1"), line.get("x2"))]
                for x, points in zip(drawn, [c["gap"], *c["t"]]):
                    self.assertAlmostEqual(x, build.GAP_ZERO + build.GAP_SCALE * points, places=1)

    def test_local_links_resolve(self):
        for path in ("README.md", "docs/method.md"):
            for link in re.findall(r'(?:\]\(|src="|srcset=")([^)"\s]+)', read(path)):
                if not link.startswith("http"):
                    self.assertTrue(((ev.ROOT / path).parent / link).exists(), f"{path}: {link}")

    def test_page_loads_nothing_from_the_network(self):
        page = read("index.html")
        self.assertIn("default-src 'none'", page)
        self.assertEqual(re.findall(r'(?:src|href|action)="(?!data:|#)[^"]*"', page), [])

    def test_page_arithmetic_matches_python(self):
        node = shutil.which("node")
        if not node:
            if os.environ.get("REQUIRE_NODE"):
                self.fail("Node.js is required here")
            self.skipTest("Node.js is not installed")
        page = read("index.html")
        model = re.search(r'<script id="model">(.*?)</script>', page, re.S).group(1)
        data = re.search(r'id="data">(.*?)</script>', page, re.S).group(1)
        script = model + """
const { projects, t95, selectors } = JSON.parse(%s), out = { samples: [], worth: [], chance: [] };
for (const name of ["primary", "follow-up", "all"])
  for (const omit of ["", ...pick(projects, name).map((r) => r.project)]) {
    const rows = pick(projects, name, omit), keys = available(rows, Object.keys(selectors));
    out.samples.push({ name, omit, scores: Object.fromEntries(keys.map((k) => [k, [hitRate(rows, k), missed(rows, k)]])),
      gaps: Object.fromEntries(keys.filter((k) => k !== "tuned").map((k) => [k, contrast(rows, "tuned", k, t95)])) });
  }
for (const ref of ["original_order", "cpu"]) out.worth.push(worth(pick(projects, "primary"), ref, 0.07, 45, 120));
for (let d = 0; d <= 8; d++) out.chance.push(randomPair(d));
console.log(JSON.stringify(out));""" % json.dumps(data)
        run = subprocess.run([node, "-"], input=script, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)
        got = json.loads(run.stdout)
        self.assertEqual(len(got["samples"]), 3 + 6 + 8 + 14)
        for s in got["samples"]:
            rows = [r for r in ev.sample(self.rows, s["name"]) if r.project != s["omit"]]
            want = ev.scores(rows)
            self.assertEqual(set(s["scores"]), set(want))
            for key, (rate, missed) in s["scores"].items():
                self.assertAlmostEqual(rate, want[key]["hit2"])
                self.assertAlmostEqual(missed, want[key]["missed"])
            for key, js in s["gaps"].items():
                deltas = [100 * (r.tuned - getattr(r, key)) / r.changes for r in rows]
                gap = sum(deltas) / len(deltas)
                spread = (sum((d - gap) ** 2 for d in deltas) / (len(deltas) - 1)) ** .5
                margin = ev.T95[len(deltas) - 1] * spread / len(deltas) ** .5
                self.assertAlmostEqual(js["gap"], gap)
                self.assertAlmostEqual(js["low"], gap - margin)
                self.assertAlmostEqual(js["high"], gap + margin)
                self.assertEqual(js["wins"], sum(d > 1e-9 for d in deltas))
        for reference, options in zip(("original_order", "cpu"), got["worth"]):
            want = ev.timing(self.primary, reference, 0.07, 45, 120)["options"]
            self.assertEqual([o["key"] for o in options], list(want))
            for o in options:
                self.assertAlmostEqual(o["gain"], want[o["key"]]["gain"])
                self.assertAlmostEqual(o["ms"], want[o["key"]]["break_even_ms"])
                self.assertAlmostEqual(o["net"], want[o["key"]]["net_min_per_1000"])
        for d, chance in enumerate(got["chance"]):
            self.assertAlmostEqual(chance, ev.random_pair(d))


if __name__ == "__main__":
    unittest.main()
