# From two test choices to a deployment decision

[Overview](../README.md) · [Run the analysis](../evaluate.py) · [Project counts](../data/results.csv) · [Primary comparisons](../data/decision.csv)

## What can be checked here?

The two CSV files hold project totals from a controlled test-selection study. Each number in a selector column counts edits where at least one of its first two tests exposed the change. The Python code reconstructs the rates, paired differences, uncertainty estimates and time scenarios from these totals. Run `python evaluate.py --sync` to refresh the data embedded in the offline page.

The sample construction, training details, additional controls, service timings and separate proposal exercise below provide context from the study. Aggregates cannot reveal which individual edits changed outcome, validate the original test labels or reproduce model training.

## What did the agent see?

For each edit, a selector had to commit to two distinct tests from eight before seeing either result. The original shortlist favoured tests that consistently reached the changed line on clean code, then tests close to the change by function, file and text. **Original order** means taking the first two in this retrieval order. The model saw a shuffled list.

The models saw the change, location, test names, parameters and code excerpts. One forward pass scored eight possible next tokens, A to H. The two highest scores selected the tests. The CPU logistic ranker had additional features from clean runs, including line coverage, proximity and call time. Every approach benefited from coverage during retrieval. None received edited-run results as input.

A test qualified as a detector when it passed on clean code and failed on the edited code twice with a consistent failure type and successful setup and teardown. The runs reversed test order and varied the seed. The experiment used defined slices of existing Python test suites. The recommendation to keep full CI concerns how a team would use earlier signals.

## Which comparisons answer which questions?

| Question | Paired difference in Hit@2 | Exact 95% bootstrap interval |
|---|---:|---:|
| Does tuning help the same 8B? | +3.72 pp | +0.85 to +6.42 |
| Does tuned 8B beat untuned 14B here? | +3.14 pp | +2.23 to +4.27 |
| Does tuned 8B improve on retrieval order? | −2.70 pp | −4.05 to −1.15 |
| Does tuned 8B beat the preselected CPU ranker? | −3.04 pp | −5.69 to −0.12 |

The main deployment comparison was against the CPU ranker selected on development data. The 8B training comparison kept the checkpoint family, prompts, input budget, quantisation and scoring procedure fixed. The 14B comparison also changes model size and base checkpoint. It cannot establish a general advantage for smaller models or equivalence between sizes.

**How the model was selected.** Nine training projects supplied 1,022 edits. Of these, 819 had both detecting and non-detecting candidates. The learning objective rewarded scoring each detector above each non-detector, with equal weight per edit. Three separate development projects supplied 362 edits for selecting among eight training recipes and ten low-cost alternatives before held-out scoring.

The chosen recipe trained rank-16 LoRA adapters on the query, key, value and output projections of [Ministral 3 8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2). It used a fixed instruction, a 1,024-token budget, shuffled candidates, a frozen NF4 backbone and BF16 computation. The [14B reference](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/e4cc03482199411cf0051723b3303e2c6a93c8b6) used the same local scoring setup.

**Other ways to spend compute.** Boosted trees with telemetry reached 77.25% on the six projects. The original CPU comparator stays fixed to avoid picking a winner after evaluation. Additional exploratory policies reached 72.30% by averaging two untuned 8B passes in opposite display orders, and 75.19% by prioritising coverage before the untuned 8B ranking. These latter two outcomes are reported context outside the CSVs.

## How much evidence is there?

All changes were controlled edits on covered lines, such as changing a boundary condition. The primary analysis retained 728 of 746 planned edits with fully resolved shortlists. It kept all 131 edits with no detector among the eight and all 183 with at least seven detectors, where every pair succeeds. Only 414 edits could change the relative scores.

For each project, divide hits by edits and take the mean across projects. The tuned hit count is the mean across seeds 41, 137 and 509 on the same edits. For example, in `packaging`, the tuned counts were 86, 83 and 83 out of 128. That gives 65.625%, below the untuned 87/128. Each request uses a single model.

| Held-out sample | Untuned 8B | Tuned 8B | CPU | Tuned leads CPU | Tuned minus CPU, 95% interval |
|---|---:|---:|---:|---:|---:|
| 728 edits, six projects | 68.73% | 72.45% | 75.49% | 1 of 6 | −5.69 to −0.12 pp |
| 665 edits, eight further projects | 64.39% | 66.45% | 68.86% | 2 of 8 | −5.63 to +0.44 pp |

The follow-up kept the selectors fixed and omitted 14B. It used the same construction process and a separate convenience sample. Both samples may share code patterns with training data or model pretraining. Neither captures the distribution of real developer mistakes.

The replay pairs scores within projects, then enumerates project resamples with replacement. Weighting each unordered sample by its number of permutations gives the exact percentile limits over all 46,656 ordered resamples for six projects. This eliminates resampling noise. The uncertainty from having only six projects remains.

Omitting any one primary project puts the tuned minus CPU gap between −4.20 and −2.04 points. Under a symmetric null, six of 64 project sign assignments produce an absolute mean at least as large as observed, a two-sided reference of 0.09375. Treat the intervals as exploratory.

## How much delay could a better selector afford?

Here the denominator changes. Of 728 primary edits, 612 had a known failure somewhere in the wider test slice. Of those, 597 had a detector in the eight. The remaining 15 require better retrieval before ranking can help.

For each project, divide the extra hits over CPU by the number of wider failures. Average those ratios to get the conditional gain. A perfect ranker scores every detectable edit, giving **+7.91 percentage points** over CPU on this basis. Seed 41, the single adapter measured for latency, gives **−2.47 points**.

```text
allowable delay (ms) = 1,000 × failure prevalence × conditional gain × useful seconds
net minutes per 1,000 edits = (allowable delay in ms − added blocking time in ms) / 60
```

Use fractions for prevalence and gain. At 5% prevalence and 60 seconds per extra warning, the best possible delay budget is 237.395 ms. The measured warm increment for seed 41 over CPU was 296.75 ms across 48 requests in three orders per policy. That gives a modelled **6.18 minutes lost per 1,000 edits**.

The original desktop clocks disagreed. An independent host timing of the entire request loop gave about 281.28 ms per call above CPU, changing the estimate to 5.92 minutes lost. Run `python evaluate.py --delay 281.28` to check. Neither figure measures developer time saved. Concurrent CI could hide work, and failure prevalence, useful lead time and operating costs need local measurement.

## Would this improve agentic coding?

A separate exercise gave a fixed proposer a first and reserve expression at 132 sites. A confirmed early failure triggered the reserve. Among 86 proposals with two passing specialist checks, ten failed the wider checks. The tuned and untuned selectors produced passing changed expressions at the same 13 sites. Some successful fallbacks simply restored the original expression.

To test transfer, sample new repository tasks before outcomes are known. First compare the original order, CPU and tuned policies on identical proposed patches. Then randomise the selector across complete agent runs with the same generator, task mix, retry budget and time limit. Let the agent revise its patch after each result and keep independent final checks hidden.

Measure the fraction of tasks resolved within budget, time to a correct patch, regressions, unchanged submissions and total compute. Report matched task outcomes and uncertainty by project. An earlier failure matters most when it changes the agent's next edit and improves the final result.
