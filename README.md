# Two Tests First

**A coding agent has just edited a function. Which two of eight tests should it run first while the full checks are pending?** Does specialising an 8B model buy more early warnings than using the same model unchanged, or moving up to 14B?

On **728 controlled Python edits** across six held-out projects, fine-tuning Ministral 3 8B raised early detection from **68.73% to 72.45%**, a gain of 3.72 percentage points. The specialist also finished 3.14 points ahead of untuned 14B. Only the first comparison holds model size fixed.

Hit@2 counts an edit when either chosen test passes on clean code and fails reproducibly after the edit. Each project counts equally. The tuned score averages three training runs on the same edits.

![The tuned 8B gained 3.72 percentage points over untuned 8B and 3.14 over untuned 14B. It trailed the original order by 2.70 points and CPU logistic regression by 3.04.](docs/comparisons.svg)

**Keep the original order and all continuous integration checks.** The shortlist already used clean test coverage. Its original order scored 75.15%. A CPU ranker with additional coverage and timing features scored 75.49%. That small margin makes it a candidate to run in parallel before changing the workflow.

## Try the decision

Download the repository and open [index.html](index.html) locally. Omit a project, switch to the eight follow-up projects, or vary the cost of waiting. The page works offline.

For the calculations, use Python 3.11+ with the standard library.

```sh
python evaluate.py
python evaluate.py --prevalence 0.05 --lead 60 --delay 100 --json
python -m unittest discover -s tests -v
```

At 5% failure prevalence and 60 useful seconds per extra warning, **even perfect selection** from these eight could justify only 237 ms of extra blocking time per edit. The measured warm overhead for one tuned model was about 297 ms. The assumptions are adjustable.

## Where the result stops

The same pattern held on 665 edits across eight further projects. Tuning lifted 8B from 64.39% to 66.45%, with the CPU ranker at 68.86%. This follow-up used the same controlled edit process and excluded 14B.

In a separate exercise with 132 constrained code proposals, **10 of 86** that passed both early specialist checks failed wider testing. Choosing useful tests is one action in an agentic coding loop. Whether it leads to better generated patches remains open.

The [method and next experiment](docs/method.md) explain the controls, uncertainty and timing assumptions. This repository recalculates the comparisons from [project counts](data/results.csv) and [primary decision data](data/decision.csv). Training, raw test runs and per-edit records are outside its scope.
