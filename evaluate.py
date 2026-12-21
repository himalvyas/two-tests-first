"""Recalculate test-selection results from project counts. No model or network required."""
import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement, product
import json
from math import factorial, isfinite, prod
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Project:
    cohort: str
    project: str
    changes: int
    base8: int
    tuned41: int
    tuned137: int
    tuned509: int
    cpu: int
    detectable: int

    def __post_init__(self):
        if self.cohort not in ("primary", "follow-up") or not self.project:
            raise ValueError("Unknown cohort or missing project")
        hits = (self.base8, self.tuned41, self.tuned137, self.tuned509, self.cpu)
        if not (self.changes > 0 and 0 <= min(hits) <= max(hits) <= self.detectable <= self.changes):
            raise ValueError(f"Inconsistent hit counts for {self.project}")

    @property
    def tuned(self):
        return fmean([self.tuned41, self.tuned137, self.tuned509])

    @property
    def delta(self):
        return (self.tuned - self.cpu) / self.changes


def read_counts(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["project"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate projects in {path.name}")
    return [{k: v if k in ("cohort", "project") else int(v) for k, v in r.items()} for r in rows]


def load(folder=ROOT / "data"):
    rows = [Project(**r) for r in read_counts(folder / "results.csv")]
    extra = {r["project"]: r for r in read_counts(folder / "decision.csv")}
    if set(extra) != {r.project for r in rows if r.cohort == "primary"}:
        raise ValueError("Mismatched primary projects")
    for r in rows:
        if r.cohort != "primary":
            continue
        d = extra[r.project]
        if not r.detectable <= d["wider_failures"] <= r.changes or d["wider_failures"] < 1:
            raise ValueError("Inconsistent wider failure count")
        if not all(0 <= d[k] <= r.detectable for k in ("base14", "original_order", "boosted_tree")):
            raise ValueError("Inconsistent secondary comparison")
    return rows, extra


def exact_interval(effects):
    """Exact percentile bootstrap over paired projects, weighting each multiset."""
    n = len(effects)
    if not 2 <= n <= 9:
        raise ValueError("Exact enumeration supports 2 to 9 projects")
    weighted = []
    for sample in combinations_with_replacement(range(n), n):
        mass = factorial(n) // prod(factorial(sample.count(i)) for i in set(sample))
        weighted.append((fmean(effects[i] for i in sample), mass))
    cumulative = 0
    low = None
    for value, mass in sorted(weighted):
        cumulative += mass
        if low is None and cumulative * 40 >= n**n:
            low = value
        if cumulative * 40 >= 39 * n**n:
            return low, value
    raise ArithmeticError("Invalid resampling mass")


def contrast(deltas):
    """Compare paired project rates. Positive values favour the tuned model."""
    low, high = exact_interval(deltas)
    n = len(deltas)
    observed = fmean(deltas)
    omitted = [fmean(deltas[:i] + deltas[i + 1:]) for i in range(n)]
    extreme = sum(abs(fmean(s * d for s, d in zip(signs, deltas))) >= abs(observed)
                  for signs in product((-1, 1), repeat=n))
    return dict(gap_pp=100 * observed, wins=sum(d > 0 for d in deltas),
                bootstrap_pp=[100 * low, 100 * high],
                leave_one_out_pp=[100 * min(omitted), 100 * max(omitted)],
                sign_flip_p=extreme / 2**n)


def summary(rows):
    training = contrast([(r.tuned - r.base8) / r.changes for r in rows])
    rates = {k: fmean(getattr(r, k) / r.changes for r in rows) for k in ("base8", "tuned", "cpu")}
    return dict(projects=len(rows), changes=sum(r.changes for r in rows), **rates,
                gain_pp=training["gap_pp"], gain_bootstrap_pp=training["bootstrap_pp"],
                gain_wins=training["wins"], gain_sign_flip_p=training["sign_flip_p"],
                **contrast([r.delta for r in rows]))


def timing(primary, extra, prevalence, lead_s, delay_ms):
    """Net developer time if every incoming change incurs the same added delay."""
    if not all(map(isfinite, [prevalence, lead_s, delay_ms])) or not (
            0 <= prevalence <= 1 and lead_s >= 0 and delay_ms >= 0):
        raise ValueError("Use prevalence in [0, 1] and finite non-negative times")

    def conditional_gain(field):
        return fmean((getattr(r, field) - r.cpu) / extra[r.project]["wider_failures"]
                     for r in primary)

    ideal, observed = conditional_gain("detectable"), conditional_gain("tuned41")
    budget_ms = 1000 * prevalence * lead_s
    return dict(prevalence=prevalence, lead_s=lead_s, delay_ms=delay_ms,
                wider_failures=sum(extra[r.project]["wider_failures"] for r in primary),
                ideal_gain_pp=100 * ideal, seed41_gain_pp=100 * observed,
                ideal_ceiling_ms=budget_ms * ideal,
                ideal_net_min_per_1000=(budget_ms * ideal - delay_ms) / 60,
                seed41_net_min_per_1000=(budget_ms * observed - delay_ms) / 60)


def snapshot(rows, extra):
    return [{**asdict(r), **extra.get(r.project, {})} for r in rows]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prevalence", type=float, default=0.05, help="Fraction with a wider failure")
    cli.add_argument("--lead", type=float, default=60, help="Useful seconds per extra warning")
    cli.add_argument("--delay", type=float, default=296.75, help="Extra blocking milliseconds per change")
    cli.add_argument("--json", action="store_true")
    cli.add_argument("--sync", action="store_true", help="Refresh the offline page from the CSVs")
    args = cli.parse_args()
    rows, extra = load()
    primary = [r for r in rows if r.cohort == "primary"]
    result = {name: summary([r for r in rows if r.cohort == name]) for name in ("primary", "follow-up")}
    result["secondary"] = {k: fmean(extra[r.project][k] / r.changes for r in primary)
                           for k in ("original_order", "base14", "boosted_tree")}
    result["tuned_vs_secondary"] = {
        k: contrast([(r.tuned - extra[r.project][k]) / r.changes for r in primary])
        for k in result["secondary"]
    }
    try:
        result["scenario"] = timing(primary, extra, args.prevalence, args.lead, args.delay)
    except ValueError as e:
        cli.error(str(e))
    if args.sync:
        page = ROOT / "index.html"
        left, tail = page.read_text(encoding="utf-8").split('<script type="application/json" id="data">')
        _, right = tail.split("</script>", 1)
        data = json.dumps(snapshot(rows, extra), separators=(",", ":")).replace("<", r"\u003c")
        page.write_text(left + '<script type="application/json" id="data">' + data + "</script>" + right,
                        encoding="utf-8", newline="\n")
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for name in ("primary", "follow-up"):
        s = result[name]
        print(f"{name}  |  {s['projects']} projects, {s['changes']} changes")
        print(f"8B {s['base8']:.2%}  |  tuned {s['tuned']:.2%}  |  CPU {s['cpu']:.2%}")
        print(f"Tuning {s['gain_pp']:+.2f} pp  |  tuned vs CPU {s['gap_pp']:+.2f} pp")
        print("95%% paired bootstrap, tuning  [%+.2f, %+.2f] pp" % tuple(s["gain_bootstrap_pp"]))
        print("95%% paired bootstrap, vs CPU  [%+.2f, %+.2f] pp" % tuple(s["bootstrap_pp"]))
        print("Omit one project, vs CPU      [%+.2f, %+.2f] pp" % tuple(s["leave_one_out_pp"]))
        print(f"Two-sided project sign-flip reference vs CPU  {s['sign_flip_p']:.5f}\n")
    print("Primary comparisons  |  differences in percentage points, tuned minus comparator")
    for key, label in (("base14", "Untuned 14B"), ("original_order", "Original order"),
                       ("boosted_tree", "Boosted trees")):
        score = result["secondary"][key]
        c = result["tuned_vs_secondary"][key]
        low, high = c["bootstrap_pp"]
        print(f"{label:15} {score:.2%}  |  {c['gap_pp']:+.2f} pp  |  95% [{low:+.2f}, {high:+.2f}]")
    print()
    t = result["scenario"]
    print(f"Scenario  |  {args.prevalence:.1%} failures, {args.lead:g} s lead, {args.delay:g} ms delay")
    print(f"Maximum useful delay, even with perfect selection  {t['ideal_ceiling_ms']:.3f} ms")
    print(f"Seed 41 net minutes per 1,000 changes  {t['seed41_net_min_per_1000']:+.2f}")


if __name__ == "__main__":
    main()
