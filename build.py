"""Regenerate the charts, tables and page data from the CSVs. Use --check to verify them."""
import argparse
import json
from html import escape
import re
import sys

import evaluate as ev

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
THEMES = {
    "light": dict(surface="#ffffff", border="#dedede", ink="#191919", muted="#666666",
                  grid="#e7e7e7", axis="#8f8f8f", model="#257de0", simple="#f47230"),
    "dark": dict(surface="#191919", border="#303030", ink="#efefef", muted="#9c9c9c",
                 grid="#303030", axis="#757575", model="#338ced", simple="#e76624"),
}
WIDTH = 860


def signed(value, places=2):
    return f"{value:+.{places}f}".replace("-", "−")


def span(interval):
    return f"{signed(interval[0])} to {signed(interval[1])}"


class Chart:
    def __init__(self, theme, height, title, description):
        self.c, self.height = THEMES[theme], height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
            f'height="{height}" font-family="{escape(FONT)}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title>', f'<desc id="d">{escape(description)}</desc>',
            f'<rect x=".5" y=".5" width="{WIDTH - 1}" height="{height - 1}" rx="12" '
            f'fill="{self.c["surface"]}" stroke="{self.c["border"]}"/>']

    def text(self, x, y, value, size=15, ink="ink", weight=400, anchor="start"):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{self.c[ink]}" text-anchor="{anchor}">{escape(value)}</text>')

    def line(self, x1, y1, x2, y2, ink="grid", width=1, extra=""):
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.1f}" x2="{x2:.2f}" y2="{y2:.1f}" '
                          f'stroke="{self.c[ink]}" stroke-width="{width}"{extra}/>')

    def finish(self):
        return "\n  ".join(self.parts) + "\n</svg>\n"


def missed_chart(result, theme):
    s = result["primary"]
    rows = s["scores"]
    chart = Chart(theme, 406, "Catchable edits missed by each approach",
                  f"Of {s['catchable']} edits that at least one of the eight tests would catch: " + ", ".join(
                      f"{ev.SELECTORS[k]} missed {v['missed']:.0f}" for k, v in rows.items()) + ".")
    chart.text(28, 40, "Fine-tuning cut the misses. The simple orderings still missed fewer.", 21, weight=650)
    chart.text(28, 64, f"Edits missed out of {s['catchable']} that one of the eight tests would catch. "
               "Six projects. Fewer is better.", 14, "muted")
    left, scale, y = 196, 5.4, 92
    chart.text(832, y + 9, "Hit@2", 13, "muted", 600, "end")
    for title, colour, keys in (
            ("No language model", "simple", [k for k in rows if k not in ev.LANGUAGE_MODELS]),
            ("Language model", "model", [k for k in rows if k in ev.LANGUAGE_MODELS])):
        chart.parts.append(f'<rect x="28" y="{y}" width="10" height="10" rx="2" fill="{chart.c[colour]}"/>')
        chart.text(45, y + 9.5, title, 13, "muted", 600)
        y += 20
        for key in keys:
            w, mid = rows[key]["missed"] * scale, y + 17
            bold = 650 if key in ("tuned", "original_order") else 400
            chart.text(28, mid + 5, ev.SELECTORS[key], 15, weight=bold)
            chart.parts.append(
                f'<path data-key="{key}" data-width="{w:.2f}" fill="{chart.c[colour]}" '
                f'd="M{left} {mid - 9}h{w - 4:.2f}q4 0 4 4v10q0 4 -4 4H{left}Z"/>')
            chart.text(left + w + 9, mid + 5, f"{rows[key]['missed']:.0f}", 15, weight=650)
            chart.text(832, mid + 5, f"{rows[key]['hit2']:.2f}%", 15, "muted", anchor="end")
            y += 36
        y += 14
    chart.line(left, 112, left, y - 20, "axis")
    chart.text(28, y + 8, "Tuned 8B is the mean of three training runs. Boosted trees were an extra "
               "comparison, not the preselected CPU ranker.", 13, "muted")
    return chart.finish()


def gap_rows(result):
    for name, key in (("primary", "base8"), ("all", "base8"), ("primary", "base14"),
                      ("primary", "original_order"), ("primary", "cpu"), ("all", "cpu")):
        yield name, key, result[name]["projects"], result[name]["tuned_minus"][key]


GAP_ZERO, GAP_SCALE = 445, 20


def gap_chart(result, theme):
    rows = list(gap_rows(result))
    chart = Chart(theme, 384, "Tuned 8B compared with each alternative", "Difference in Hit@2, in percentage points, with "
                  "95% t-intervals over projects: " + "; ".join(
                      f"versus {ev.SELECTORS[k]} on {n} projects {signed(c['gap'])}, {span(c['t'])}"
                      for _, k, n, c in rows) + ".")
    chart.text(28, 40, "Ahead of the untuned models, behind the simple orderings", 21, weight=650)
    chart.text(28, 64, "Tuned 8B minus each alternative, Hit@2 percentage points. Lines are 95% t-intervals "
               "over projects.", 14, "muted")
    x = lambda v: GAP_ZERO + GAP_SCALE * v
    top, bottom = 104, 104 + 40 * len(rows)
    for tick in range(-8, 9, 4):
        chart.line(x(tick), top, x(tick), bottom, "axis" if tick == 0 else "grid", 1)
        chart.text(x(tick), bottom + 20, signed(tick, 0) if tick else "0", 13, "muted", anchor="middle")
    chart.text(x(-.4), 96, "alternative better", 13, "muted", anchor="end")
    chart.text(x(.4), 96, "tuned better", 13, "muted")
    for i, (name, key, n, c) in enumerate(rows):
        y = top + 20 + 40 * i
        chart.text(28, y + 5, ev.SELECTORS[key], 15, weight=600 if name == "all" else 400)
        chart.text(236, y + 5, f"{n} projects", 13, "muted", 600 if name == "all" else 400, "end")
        ident = f' id="{name}-{key}" stroke-linecap="round"'
        chart.line(x(c["t"][0]), y, x(c["t"][1]), y, "model", 2, ident)
        chart.parts.append(f'<circle id="{name}-{key}-gap" cx="{x(c["gap"]):.2f}" cy="{y}" r="6" '
                           f'fill="{chart.c["model"]}" stroke="{chart.c["surface"]}" stroke-width="2"/>')
        chart.text(692, y + 5, signed(c["gap"]), 15, weight=650, anchor="end")
        chart.text(832, y + 5, span(c["t"]), 13, "muted", anchor="end")
    return chart.finish()


def table(header, rows):
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def scores_table(result):
    s = result["primary"]
    rows = []
    for key, v in sorted(s["scores"].items(), key=lambda kv: -kv[1]["hit2"]):
        name = ev.SELECTORS[key]
        rows.append([f"**{name}**" if key in ("tuned", "original_order") else name,
                     "Yes" if key in ev.LANGUAGE_MODELS else "No",
                     f"{v['hit2']:.2f}%", f"{v['missed']:.0f}"])
    rows.append(["*Best possible from the eight*", "", f"{s['ceiling']:.2f}%", "0"])
    return table(["First two tests chosen by", "Language model", "Hit@2",
                  f"Missed, of {s['catchable']} catchable"], rows)


def contrast_table(result):
    rows = []
    for name, title in ev.SAMPLES.items():
        s = result[name]
        for key, c in s["tuned_minus"].items():
            rows.append([f"{ev.SELECTORS[key]}, {s['projects']} projects", signed(c["gap"]), span(c["t"]),
                         span(c["bootstrap"]) if c["bootstrap"] else "not computed",
                         f"{c['wins']} of {s['projects']}", f"{c['sign_flip_p']:.4f}"])
    return table(["Tuned 8B minus", "Points", "95% t-interval", "95% bootstrap", "Projects won",
                  "Sign-flip p"], rows)


def timing_table(result):
    names = {**ev.SELECTORS, "detectable": "Perfect choice from the eight", "tuned41": "Tuned 8B, seed 41"}
    rows = [[names[k], f"{signed(v['gain'])}", f"{v['break_even_ms']:.0f} ms" if v["gain"] > 0 else "Never pays"]
            for k, v in result["scenario"]["options"].items()]
    return table(["Replace the original order with", "Extra failures caught, points", "Longest wait worth paying"], rows)


def between(text, start, end, body):
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"Expected exactly one {start} block")
    return pattern.sub(lambda _: start + body + end, text)


def outputs():
    """Every generated file and the content it should have."""
    rows = ev.load()
    result = ev.report(rows)
    files = {}
    for theme in THEMES:
        files[f"docs/missed-{theme}.svg"] = missed_chart(result, theme)
        files[f"docs/comparisons-{theme}.svg"] = gap_chart(result, theme)
    for path, blocks in {"README.md": {"scores": scores_table},
                         "docs/method.md": {"contrasts": contrast_table, "timing": timing_table}}.items():
        text = (ev.ROOT / path).read_text(encoding="utf-8")
        for name, make in blocks.items():
            text = between(text, f"<!-- generated:{name} -->", "<!-- /generated -->", f"\n{make(result)}\n")
        files[path] = text
    data = json.dumps(ev.snapshot(rows), separators=(",", ":")).replace("<", r"\u003c")
    files["index.html"] = between((ev.ROOT / "index.html").read_text(encoding="utf-8"),
                                  '<script type="application/json" id="data">', "</script>", data)
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="fail if a generated file is out of date")
    args = cli.parse_args()
    stale = []
    for path, content in outputs().items():
        target = ev.ROOT / path
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            stale.append(path)
            if not args.check:
                target.write_text(content, encoding="utf-8", newline="\n")
    print(("Out of date: " if args.check else "Updated: ") + ", ".join(stale) if stale else "Everything is up to date.")
    if args.check and stale:
        sys.exit("Run python build.py and commit the result.")


if __name__ == "__main__":
    main()
