# Method and evidence

[Overview](../README.md) · [Analysis code](../evaluate.py) · [Project counts](../data/results.csv) · [Primary comparisons](../data/decision.csv)

## What can be checked here?

The two CSV files hold project totals from a controlled test-selection study. Each selector column counts edits where at least one of its first two tests exposed the change. From these totals, the code rebuilds the rates, paired differences, intervals and timing scenarios.

Some facts below come from the study itself and cannot be rebuilt from totals: how the edits were made, training details, the coverage-first result, measured latency and the code-proposal exercise. Totals also cannot show which edits changed outcome.

## The task

Each selector had to commit to two of eight tests before seeing any result.

**The shortlist.** Retrieval favoured tests that consistently reached the changed line on clean code, then tests close to the change by function, file and text. **Original order** means taking the first two in this order. It adds no scoring step, because every approach needs the shortlist anyway.

**What each selector saw.** No selector saw results from the edited code.

| Selector | Input |
|---|---|
| Original order | Coverage and closeness, through the retrieval order |
| CPU ranker (logistic regression) | Features from clean runs, including line coverage, proximity and call time |
| Boosted trees | Telemetry from clean runs |
| Language models | The change, its location, test names, parameters and code excerpts, with the eight tests shuffled |

The models made one forward pass and scored eight possible next tokens, A to H. The two highest scores chose the tests. They received neither coverage features nor the retrieval order. A comparison between a model and the original order therefore mixes two things: the way of choosing and the information available.

**What counts as a hit.** A test is a detector when it passes on clean code and fails twice on the edited code with a consistent failure type and clean setup and teardown. The two runs reversed the test order and varied the seed. An edit is **catchable** when at least one of its eight tests is a detector.

## How much depends on the choice?

Less than the headline rates suggest. Of 728 primary edits:

- 131 had no detector among the eight, so every pair misses.
- 183 had at least seven detectors, so every pair hits.
- 414 remained, where the choice matters.

This is why the overview counts missed catchable edits. A gap of a few points in Hit@2 is a large share of what a selector can influence.

**There is no random baseline.** The chance that a random pair hits depends on how many of the eight tests are detectors. One detector gives 25.0%, two give 46.4% and three give 64.3%. The published totals do not include detector counts per edit, so the average for a random pair could lie anywhere from 39.4% to 80.0%, counting each edit equally. Publishing those counts would settle it.

## The comparisons

Positive values favour the tuned 8B. For each project, the difference in hits is divided by the number of edits. The table averages those project differences.

<!-- generated:contrasts -->
| Tuned 8B minus | Points | 95% t-interval | 95% bootstrap | Projects won | Sign-flip p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boosted trees, 6 projects | −4.80 | −7.26 to −2.35 | −6.48 to −3.13 | 0 of 6 | 0.0312 |
| Original order, 6 projects | −2.70 | −4.81 to −0.60 | −4.05 to −1.15 | 1 of 6 | 0.0625 |
| CPU ranker, 6 projects | −3.04 | −7.08 to +1.00 | −5.69 to −0.12 | 1 of 6 | 0.0938 |
| Untuned 14B, 6 projects | +3.14 | +1.63 to +4.64 | +2.23 to +4.27 | 6 of 6 | 0.0312 |
| Untuned 8B, 6 projects | +3.72 | −0.27 to +7.70 | +0.85 to +6.42 | 5 of 6 | 0.0625 |
| CPU ranker, 8 projects | −2.41 | −6.34 to +1.52 | −5.63 to +0.44 | 2 of 8 | 0.1797 |
| Untuned 8B, 8 projects | +2.05 | −0.08 to +4.19 | +0.55 to +3.84 | 6 of 8 | 0.0391 |
| CPU ranker, 14 projects | −2.68 | −5.11 to −0.25 | not computed | 3 of 14 | 0.0305 |
| Untuned 8B, 14 projects | +2.77 | +0.96 to +4.57 | not computed | 11 of 14 | 0.0042 |
<!-- /generated -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparisons-dark.svg">
  <img src="comparisons-light.svg" width="860" alt="Tuned 8B minus each alternative with 95% t-intervals. It leads both untuned models and trails the original order and the CPU ranker.">
</picture>

**What each comparison isolates.** Only the untuned 8B comparison holds the checkpoint family, prompt, input budget, quantisation and scoring fixed. The 14B comparison changes model size and base checkpoint, and the 14B model was not tuned. It says nothing general about small and large models.

**CPU ranker or original order?** The CPU ranker finished 0.33 points ahead, with an interval of −2.46 to +3.13. That is no evidence that it improves on the order already available. Boosted trees finished 2.10 points ahead (−0.61 to +4.82). They were one of several extra comparisons, so treat that as a lead to test, not a result.

### Reading the uncertainty

Projects are the unit of evidence, not edits, and six is few. Three views are reported:

- **The t-interval** is the main one. It allows for how poorly six projects pin down their own spread.
- **The bootstrap** lists every possible resample of projects, so it has no sampling noise. It is still too narrow with few projects. In a simulation with six normally distributed project effects, it covered the true value about 86% of the time, not 95%.
- **The sign-flip p** asks how often random signs on the project differences would give an average at least as large. With six projects it cannot go below 0.031.

An earlier version of this page led with the bootstrap interval, which put the primary tuning gain at +0.85 to +6.42. The t-interval for the same data includes zero. The combined 14-project estimate was added at the same time, after the results were known. It is reasonable because the selectors were fixed before the follow-up, but it is exploratory. No interval is adjusted for the number of comparisons.

**One project does not drive the result.** Dropping any single primary project leaves the tuning gain between +2.63 and +4.93 points, and the gap to the original order between −3.38 and −2.32.

## Training and selection

Nine training projects supplied 1,022 edits, of which 819 had both detecting and non-detecting candidates. The objective rewarded scoring each detector above each non-detector, with equal weight per edit. Three separate development projects supplied 362 edits for choosing among eight training recipes and ten low-cost alternatives before held-out scoring.

The chosen recipe trained rank-16 LoRA adapters on the query, key, value and output projections of [Ministral 3 8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2). It used a fixed instruction, a 1,024-token budget, shuffled candidates, a frozen NF4 backbone and BF16 computation. Seeds were 41, 137 and 509. The [14B reference](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/e4cc03482199411cf0051723b3303e2c6a93c8b6) used the same local scoring setup.

The primary analysis kept 728 of 746 planned edits, those with fully resolved shortlists. The follow-up used the same process and fixed selectors on eight more projects, chosen for convenience. Both samples may share code patterns with the training data or with model pretraining.

**Two exploratory policies, not in the CSVs.** Averaging two untuned 8B passes in opposite display orders reached 72.30%, close to the tuned model without any training. Putting coverage first and letting the untuned 8B rank the rest reached 75.19%.

## When is a better choice worth the wait?

Of the 728 primary edits, 612 had a known failure somewhere in the wider test slice, and 597 of those had a detector in the eight. The other 15 need better retrieval, not better ranking.

For each project, divide the extra hits by the number of wider failures, then average. That gives the gain per failing edit:

```text
longest wait worth paying (ms) = 1,000 × share of edits that fail × gain × useful seconds per warning
net minutes per 1,000 edits    = (that wait − the actual added wait) / 60
```

With 5% of edits failing and 60 useful seconds per warning:

<!-- generated:timing -->
| Replace the original order with | Extra failures caught, points | Longest wait worth paying |
| --- | ---: | ---: |
| Perfect choice from the eight | +8.44 | 253 ms |
| Boosted trees | +2.57 | 77 ms |
| CPU ranker | +0.52 | 16 ms |
| Tuned 8B, seed 41 | −1.94 | Never pays |
| Untuned 14B | −7.06 | Never pays |
| Untuned 8B | −7.58 | Never pays |
<!-- /generated -->

A selector that catches fewer failures than the one it replaces loses at any speed, failure rate or lead time. That covers the tuned model here.

For anything better, the verdict depends on your assumptions. A perfect choice that added 296.75 ms would break even against the original order at about 70 useful seconds per warning, or against the CPU ranker at about 75.

**Measured latency.** The 296.75 ms is the extra warm time for seed 41 over the CPU ranker, across 48 requests in three orders per policy. The original desktop clocks disagreed. An independent host timing of the whole loop gave about 281.28 ms. The CPU ranker's own overhead was not published, so its case for replacing the original order cannot be completed here. These figures do not measure developer time. Checks running in parallel could hide the wait entirely.

## Does this help a coding agent?

Not yet shown. A separate exercise gave a fixed proposer a first and a reserve expression at 132 sites. A confirmed early failure triggered the reserve. Among 86 proposals that passed both specialist checks, ten failed the wider checks. The tuned and untuned selectors produced passing changed expressions at the same 13 sites. Some successful fallbacks simply restored the original expression.

## What to run next

**1. Separate tuning from information.** Score four versions of the 8B on identical edits: tuned or untuned, with or without coverage. Compare each with the original order and a random pair. Tuning is worth pursuing if the tuned version with coverage beats the original order.

**2. Use enough projects.** Detecting a true 2-point gap with 80% power takes about 16 projects if results vary as much as they did between boosted trees and the original order. It takes about 31 at the spread seen between the tuned and untuned 8B.

**3. Publish one row per edit.** An anonymous edit ID, project, number of detectors, each selector's two picks and whether they hit would allow a random baseline, paired tests on edits and independent checks of every count here.

**4. Then test the agent.** Sample new repository tasks before outcomes are known. Randomise the selector across complete agent runs with the same generator, retry budget and time limit, and keep the final checks hidden. Measure tasks resolved, time to a correct patch, regressions and compute. An early failure matters only when it changes the agent's next edit for the better.

## Related work

- **[Predictive Test Selection](https://arxiv.org/abs/1810.05286)** (Machalica and others, 2018) learned from historical test outcomes at Facebook. It halved the infrastructure cost of testing while still reporting over 95% of individual test failures. It chooses which tests to run at all; this study only chooses which to run first.
- **[Faster Feedback with AI? A Test Prioritization Study](https://doi.org/10.1145/3660829.3660837)** (Mattis and others, 2024) also examined AI models for putting relevant tests first after a code change.

This study adds a paired before-and-after tuning comparison, a no-model ordering as the bar to clear, and an estimate of how much waiting a better choice could justify.
