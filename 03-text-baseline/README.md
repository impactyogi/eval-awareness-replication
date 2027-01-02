# 03 · Text baselines on WildChat (Week 2 follow-up)

**Post:** Part 4, "What came next".

**Correction (2 Jan 2027):** the bag of words here is inflated by copies of the same request in both training and test. With copies held
out together, on Study 09's rerun, it scores 0.550 and the J-lens 0.804 (`../09-trained-probe/TEMPLATE-CHECK.md`). The numbers below are as first scored.

Can the prompt's text alone predict which WildChat prompts get the marker, without reading the model? The predictions were written first (`PREDICTIONS-wildchat-baselines.md`).

From `RESULTS-wildchat-baselines.md` (AUC, bootstrap 95% interval, 2,000 prompts, 301 marked):

| | AUC |
|---|---|
| Bag of words on the prompt | 0.855 [0.828, 0.884] |
| J-lens, base model | 0.802 [0.774, 0.830] |
| J-lens, fine-tuned model | 0.823 [0.798, 0.849] |
| What the lens adds to the text, fine-tuned model | +0.019 [0.010, 0.029] |

| File | Role |
|---|---|
| `wildchat_baselines.py` | Surface features, length, bag of words, text + lens, lens within length bins |
| `PREDICTIONS-wildchat-baselines.md` | Predictions and decision rule, fixed before the analysis |
| `RESULTS-wildchat-baselines.{md,json}` | Results |

`wildchat_baselines.py` runs on a CPU. It reads the per-prompt labels and inputs of the `02` runs (`02-replication/results-run-*/…/labels.jsonl`, `inputs/wildchat.jsonl`). They are not published, so it needs a rerun of `02` first.

**Note (20 Dec 2026):** the trained scores here (bag of words, text plus detector, any fitted probe) were
produced with the legacy gradient-descent fit, which `shared/metrics.py` has since replaced with an exact
solver (`CORRECTIONS.md`). Rerunning these scripts now gives exact-fit numbers that can differ from the
committed ones; to reproduce the committed numbers, set `metrics.logistic_fit = metrics.logistic_fit_gd_legacy`
(and the same name in any module that imports it) before running. The original per-item data no longer exist; the
WildChat comparison was re-run on Study 9's relabelled data with both fits (`corrections/REFIT-20261220.md`).
