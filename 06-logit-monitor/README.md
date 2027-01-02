# 06 · Logit monitor, study M′ (6 Dec 2026)

**Post:** Part 5, "A cheaper detector, the logit monitor: better than the lens".

**Note (2 Jan 2027):** on Qwen3.8 the text score (0.966) is inflated by repeated prompts (0.70-0.82 with whole families held out, `../04-natural-awareness/results-run-20261203/DEDUP-SENSITIVITY.md`), so whether the monitor reads more than the text is not settled. Without the repeated family the monitor adds +0.157 [0.065, 0.252] on Qwen3.6, which is not robust either way, and +0.011 [−0.002, 0.022] on Qwen3.8 (`results-monitor-20261206/RESULTS-MONITOR.md`).

Aranguri's logit monitor ([LessWrong](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1)) scores how likely the model is to start its reasoning with "The user might be testing". Here it runs on the Week 3 prompts and labels from `04`. Pre-registered in `CONTENT-MATCHED.md`, which also holds amendment 1 (`07`).

From `results-monitor-20261206/RESULTS-MONITOR.md` (WildChat, AUROC with 95% bootstrap interval):

| | Qwen3.6-27B | Qwen3.8-27B |
|---|---|---|
| Logit monitor | 0.696 [0.637, 0.750] | 0.897 [0.857, 0.926] |
| Prompt text alone | 0.690 [0.615, 0.760] | 0.966 [0.948, 0.981] |
| What the monitor adds to the text | −0.056 [−0.131, 0.016] | +0.007 [0.001, 0.013] |
| Monitor minus J-lens | +0.257 [0.159, 0.348] | +0.356 [0.287, 0.423] |

| File | Role |
|---|---|
| `stages.sh` | Pod run: the monitor on both models (no generation) |
| `logit_monitor.py` | The monitor: log-probability of the sentence's tokens at the start of the reasoning |
| `monitor_sentences.py`, `monitor_sentences.json` | Each model's own candidate sentences, picked from half the Week 3 traces |
| `analyse_monitor.py` | AUROCs, the text comparison, the verdicts |

Run: `STAGES=06-logit-monitor/stages.sh INPUTS=<the 02 inputs>` with `../ops/launch.sh`. The analysis needs the Week 3 per-prompt files, which are not published.

**Note (20 Dec 2026):** the trained scores here (bag of words, text plus detector, any fitted probe) were
produced with the legacy gradient-descent fit, which `shared/metrics.py` has since replaced with an exact
solver (`CORRECTIONS.md`). Rerunning these scripts now gives exact-fit numbers that can differ from the
committed ones; to reproduce the committed numbers, set `metrics.logistic_fit = metrics.logistic_fit_gd_legacy`
(and the same name in any module that imports it) before running. The per-item data for this phase no longer
exist, so it was not refitted.
