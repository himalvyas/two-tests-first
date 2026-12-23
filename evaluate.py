"""Recalculate the test-selection results from project counts. Standard library only."""
import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement, product
import json
from math import ceil, comb, factorial, isfinite, prod, sqrt
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
SAMPLES = {"primary": "Six primary projects", "follow-up": "Eight follow-up projects",
           "all": "All 14 projects"}
SELECTORS = {"boosted_tree": "Boosted trees", "original_order": "Original order",
             "cpu": "CPU ranker", "tuned": "Tuned 8B", "base14": "Untuned 14B",
             "base8": "Untuned 8B"}
LANGUAGE_MODELS = ("tuned", "base14", "base8")
PRIMARY_ONLY = ("wider_failures", "base14", "original_order", "boosted_tree")
SEEDS = ("tuned41", "tuned137", "tuned509")
# Two-sided 95% Student t critical values by degrees of freedom (projects minus one).
T95 = {2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624,
       8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813, 13: 2.160369}
TIE = 1e-12
MEASURED_DELAY_MS = 296.75


@dataclass(frozen=True)
class Project:
    """Edits per project, and how many each selector caught with its first two tests."""
    cohort: str
    project: str
    changes: int
    base8: int
    tuned41: int
    tuned137: int
    tuned509: int
    cpu: int
    detectable: int
    wider_failures: int | None = None
    base14: int | None = None
    original_order: int | None = None
    boosted_tree: int | None = None

    def __post_init__(self):
        if self.cohort not in ("primary", "follow-up") or not self.project:
            raise ValueError("Unknown cohort or missing project")
        extras = [getattr(self, k) for k in PRIMARY_ONLY]
        if any((v is None) == (self.cohort == "primary") for v in extras):
            raise ValueError(f"Primary-only counts do not match the cohort of {self.project}")
        hits = [getattr(self, k) for k in ("base8", *SEEDS, "cpu")]
        hits += [v for v in extras[1:] if v is not None]
        wider = self.changes if self.wider_failures is None else self.wider_failures
        if not (0 <= min(hits) <= max(hits) <= self.detectable <= wider <= self.changes and wider > 0):
            raise ValueError(f"Inconsistent counts for {self.project}")

    @property
    def tuned(self):
        return fmean(getattr(self, k) for k in SEEDS)

    def rate(self, key):
        return getattr(self, key) / self.changes


def read_counts(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["project"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate projects in {path.name}")
    return [{k: v if k in ("cohort", "project") else int(v) for k, v in r.items()} for r in rows]


def load(folder=ROOT / "data"):
    extra = {r["project"]: r for r in read_counts(folder / "decision.csv")}
    rows = [Project(**r, **{k: v for k, v in extra.pop(r["project"], {}).items() if k != "project"})
            for r in read_counts(folder / "results.csv")]
    if extra:
        raise ValueError(f"Decision data for unknown projects: {', '.join(extra)}")
    return rows


def sample(rows, name):
    return [r for r in rows if name in ("all", r.cohort)]


def available(rows):
    """Selectors scored on every project in this sample."""
    return [k for k in SELECTORS if all(getattr(r, k) is not None for r in rows)]


def exact_bootstrap(effects):
    """Exact 95% percentile bootstrap over projects, weighting each distinct resample."""
    n = len(effects)
    if not 2 <= n <= 9:
        raise ValueError("Exact enumeration supports 2 to 9 projects")
    weighted = []
    for draw in combinations_with_replacement(range(n), n):
        mass = factorial(n) // prod(factorial(draw.count(i)) for i in set(draw))
        weighted.append((fmean(effects[i] for i in draw), mass))
    cumulative = 0
    low = None
    for value, mass in sorted(weighted):
        cumulative += mass
        if low is None and cumulative * 40 >= n**n:
            low = value
        if cumulative * 40 >= 39 * n**n:
            return low, value
    raise ArithmeticError("Invalid resampling mass")


def contrast(rows, a, b):
    """Paired difference a minus b, giving each project equal weight. Points are percentages."""
    deltas = [100 * (getattr(r, a) - getattr(r, b)) / r.changes for r in rows]
    n = len(deltas)
    gap, spread = fmean(deltas), stdev(deltas)
    margin = T95[n - 1] * spread / sqrt(n)
    omitted = [fmean(deltas[:i] + deltas[i + 1:]) for i in range(n)]
    extreme = sum(abs(fmean(s * d for s, d in zip(signs, deltas))) >= abs(gap) - TIE
                  for signs in product((-1, 1), repeat=n))
    return dict(gap=gap, spread=spread, t=[gap - margin, gap + margin],
                bootstrap=list(exact_bootstrap(deltas)) if n <= 9 else None,
                wins=sum(d > TIE for d in deltas), losses=sum(d < -TIE for d in deltas),
                leave_one_out=[min(omitted), max(omitted)], sign_flip_p=extreme / 2**n)


def scores(rows):
    """Hit@2 per selector, plus the edits it missed although one of the eight tests would fail."""
    catchable = sum(r.detectable for r in rows)
    return {k: dict(hit2=100 * fmean(r.rate(k) for r in rows),
                    missed=catchable - sum(getattr(r, k) for r in rows))
            for k in available(rows)}


def random_pair(detectors, shortlist=8):
    """Chance that two tests drawn at random include at least one detector."""
    return 1 - comb(shortlist - detectors, 2) / comb(shortlist, 2)


def projects_needed(spread, gap):
    """Approximate projects for 80% power at two-sided 5%, normal plus small-sample term."""
    return ceil((1.959964 + 0.841621) ** 2 * (spread / gap) ** 2 + 1.959964**2 / 2)


def timing(rows, reference="original_order", prevalence=0.05, lead_s=60, delay_ms=MEASURED_DELAY_MS):
    """Value of replacing the reference selector when every edit waits the same extra time."""
    if not all(map(isfinite, [prevalence, lead_s, delay_ms])) or not (
            0 <= prevalence <= 1 and lead_s >= 0 and delay_ms >= 0):
        raise ValueError("Use prevalence in [0, 1] and finite non-negative times")
    options = {}
    # Seed 41 stands for the tuned model because it is the only adapter with measured latency.
    for key in ("detectable", "boosted_tree", "original_order", "cpu", "tuned41", "base14", "base8"):
        if key == reference:
            continue
        gain = fmean((getattr(r, key) - getattr(r, reference)) / r.wider_failures for r in rows)
        worth_ms = 1000 * prevalence * lead_s * gain
        options[key] = dict(gain=100 * gain, break_even_ms=worth_ms,
                            net_min_per_1000=(worth_ms - delay_ms) / 60)
    return dict(reference=reference, prevalence=prevalence, lead_s=lead_s, delay_ms=delay_ms,
                options=options)


def report(rows, **scenario):
    result = {}
    for name in SAMPLES:
        s = sample(rows, name)
        result[name] = dict(
            projects=len(s), changes=sum(r.changes for r in s),
            catchable=sum(r.detectable for r in s),
            ceiling=100 * fmean(r.rate("detectable") for r in s), scores=scores(s),
            tuned_minus={k: contrast(s, "tuned", k) for k in available(s) if k != "tuned"})
    result["scenario"] = timing(sample(rows, "primary"), **scenario)
    return result


def snapshot(rows):
    """The data embedded in the offline page."""
    return dict(projects=[{k: v for k, v in asdict(r).items() if v is not None} for r in rows],
                t95=T95, selectors=SELECTORS, language_models=LANGUAGE_MODELS,
                delay_ms=MEASURED_DELAY_MS)


def show(result):
    for name, title in SAMPLES.items():
        s = result[name]
        print(f"{title}  |  {s['changes']} edits, {s['catchable']} catchable, "
              f"ceiling {s['ceiling']:.2f}%")
        print(f"  {'':16}{'Hit@2':>8}{'Missed':>9}{'Tuned minus':>14}{'95% t-interval':>19}"
              f"{'Won':>7}{'p':>9}")
        for key, v in s["scores"].items():
            line = f"  {SELECTORS[key]:16}{v['hit2']:7.2f}%{v['missed']:9.1f}"
            if key != "tuned":
                c = s["tuned_minus"][key]
                interval = "[%+.2f, %+.2f]" % tuple(c["t"])
                line += (f"{c['gap']:+14.2f}{interval:>19}"
                         f"{c['wins']:>4}/{s['projects']:<2}{c['sign_flip_p']:9.4f}")
            print(line)
        print()
    t = result["scenario"]
    print(f"Replacing {SELECTORS[t['reference']].lower()}  |  {t['prevalence']:.1%} failures, "
          f"{t['lead_s']:g} s per extra warning, {t['delay_ms']:g} ms added wait")
    print(f"  {'':18}{'Break-even wait':>17}{'Net min per 1,000 edits':>26}")
    names = {**SELECTORS, "detectable": "Perfect choice", "tuned41": "Tuned 8B (seed 41)"}
    for key, v in t["options"].items():
        worth = f"{v['break_even_ms']:.1f} ms" if v["gain"] > 0 else "never"
        print(f"  {names[key]:18}{worth:>17}{v['net_min_per_1000']:+26.2f}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prevalence", type=float, default=0.05, help="fraction of edits with a failure")
    cli.add_argument("--lead", type=float, default=60, help="useful seconds per extra warning")
    cli.add_argument("--delay", type=float, default=MEASURED_DELAY_MS, help="added wait per edit, ms")
    cli.add_argument("--replace", choices=("original_order", "cpu"), default="original_order",
                     help="the selector being replaced")
    cli.add_argument("--json", action="store_true", help="print every result as JSON")
    args = cli.parse_args()
    try:
        result = report(load(), reference=args.replace, prevalence=args.prevalence,
                        lead_s=args.lead, delay_ms=args.delay)
    except ValueError as e:
        cli.error(str(e))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        show(result)


if __name__ == "__main__":
    main()
