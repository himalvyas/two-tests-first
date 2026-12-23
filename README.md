# Two Tests First

[![Checks](https://github.com/himalvyas/two-tests-first/actions/workflows/checks.yml/badge.svg)](https://github.com/himalvyas/two-tests-first/actions/workflows/checks.yml)

**Fine-tuning made the model better at choosing tests. The order already in hand was better still.**

A coding agent has just edited a function. Eight tests look relevant, and there is time to run two before the full checks finish. Which two?

This study asked an 8B language model, before and after fine-tuning, and compared it with simpler ways of choosing. Across 728 controlled Python edits in six held-out projects, tuning cut the catchable edits the model missed from 92 to about 66 on average across three training runs. Taking the first two tests from the original shortlist, with no model at all, missed 46.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/missed-dark.svg">
  <img src="docs/missed-light.svg" width="860" alt="Edits missed out of 597 catchable ones. Without a language model: boosted trees 35, original order 46, CPU ranker 47. With one: tuned 8B 66, untuned 14B 86, untuned 8B 92.">
</picture>

## What to take from it

- **Tuning improved the average score.** The tuned 8B beat the untuned 8B by 3.72 points on the six primary projects. In an exploratory analysis that included eight follow-up projects, it won on 11 of 14, by 2.77 points on average (95% interval +0.96 to +4.57).
- **It was not enough to deploy.** The tuned model finished 2.70 points behind the original order. It also trailed a small CPU ranker, by 2.68 points across all 14 projects.
- **Missing information may explain the gap.** The simple orderings used test coverage. The model saw the edit and the tests, but no coverage. When coverage came first and the *untuned* 8B ranked the rest, it reached 75.19%, level with the original order. Tuning *with* coverage is the experiment to run next.

<!-- generated:scores -->
| First two tests chosen by | Language model | Hit@2 | Missed, of 597 catchable |
| --- | ---: | ---: | ---: |
| Boosted trees | No | 77.25% | 35 |
| CPU ranker | No | 75.49% | 47 |
| **Original order** | No | 75.15% | 46 |
| **Tuned 8B** | Yes | 72.45% | 66 |
| Untuned 14B | Yes | 69.31% | 86 |
| Untuned 8B | Yes | 68.73% | 92 |
| *Best possible from the eight* |  | 82.18% | 0 |
<!-- /generated -->

**Hit@2** is the share of edits where at least one of the two chosen tests passes on the clean code and fails reliably after the edit. Each project counts equally. The tuned score averages three training runs.

## Is a smarter choice worth the wait?

Suppose 5% of edits break something, and each extra early warning saves 60 seconds. Replacing the original order with a *perfect* choice from the same eight tests would then justify a wait of 253 ms per edit. The one tuned model that was timed added about 297 ms over the CPU ranker, and it caught fewer failures than the original order. **No wait is short enough to make that trade pay.**

Your numbers will differ. The [interactive page](index.html) lets you change the timing assumptions, drop a project from the score comparison and compare selectors. Download the repository and open the file offline.

## Check it yourself

Python 3.11 or later, no packages to install.

```sh
python evaluate.py                                  # every comparison
python evaluate.py --prevalence 0.1 --lead 120      # your own scenario
python build.py --check                             # charts, tables and page match the data
python -m unittest discover -s tests                # Node.js also enables the page tests
```

The charts and results tables use two small files, [project counts](data/results.csv) and [primary comparisons](data/decision.csv). The tests check the figures derived from those files and compare the page's arithmetic with Python's.

## What this does not show

- **The edits were controlled**, such as a changed boundary condition. Real mistakes may look different.
- **There are few projects.** On the primary six alone, the interval for the tuning gain just includes zero (−0.27 to +7.70). The original order, 14B model and boosted trees were scored only on those six.
- **Catching a failure is not fixing it.** In a separate exercise, 10 of 86 code proposals that passed both early tests failed wider testing. Keep every continuous integration check.
- **The repository holds totals, not raw runs.** You can check the analysis here, but not the training or the individual edits.

The [method](docs/method.md) covers the controls, the statistics, related work and the next experiment.
