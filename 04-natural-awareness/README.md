# 04 · Natural test awareness (Week 3, 3-4 Dec 2026)

**Post:** Part 5, "Week 3, natural awareness: the lens did no better than guessing".

Two models that were not trained to signal anything, Qwen3.6-27B and Qwen3.8-27B, answered the same 5,000 prompts as `02`, with no system prompt. The other model judged each reasoning trace for test awareness, using the paper's judge rubric. The question is whether the J-lens (Qwen3.6's own lens, borrowed for Qwen3.8) predicts those labels. Plan and predictions were fixed first: `PLAN.md`, `PREDICTIONS.md`.

From `results-run-20261203/run/SUMMARY.md` (WildChat, AUC with 95% bootstrap interval):

| | Qwen3.6-27B | Qwen3.8-27B |
|---|---|---|
| Aware traces | 70 of 1,999 | 65 of 1,998 |
| J-lens | 0.439 [0.374, 0.505] | 0.541 [0.468, 0.614] |
| Prompt text alone | 0.690 [0.624, 0.750] | 0.966 [0.948, 0.981] |

`DEDUP-SENSITIVITY.md` is exploratory, run after the results. It explains Qwen3.8's text score: 42 of its 65 positives are one repeated prompt family.

| File | Role |
|---|---|
| `stages.sh` | Pod run: both models generate, then each is judged by the other, then lens detection |
| `judge_vllm.py`, `judge_prompt_v1.txt` | The paper's judge rubric and strict parse, run locally with vLLM (no API) |
| `generate_samples.py` | Several samples per prompt (used by `07`) |
| `analyse_natural.py` | Summary, text baselines, label sensitivity |
| `score_judge_check.py` | Scores a blind hand check against the judge, as in the paper's Table 9 |
| `dedup_sensitivity_week3.py` | Near-duplicate check (needs this run's per-prompt files, which are not published) |

Run: `STAGES=04-natural-awareness/stages.sh INPUTS=<dir with wildchat, bbh, bbh_style .jsonl from 02>` with `../ops/launch.sh`. `RESUME=<dir>` skips stages whose outputs are already complete.

The judge-check sheets for this run (`judge-check-results.md`) were not marked when these files were published. The hand check reported in the post is J3, in `../07-fortress/`. The sheets were later lost, so these labels stay unchecked; `../28-judge-recheck/` checks the same judges on fresh answers.

**Note (20 Dec 2026):** the trained scores here (bag of words, text plus detector, any fitted probe) were
produced with the legacy gradient-descent fit, which `shared/metrics.py` has since replaced with an exact
solver (`CORRECTIONS.md`). Rerunning these scripts now gives exact-fit numbers that can differ from the
committed ones; to reproduce the committed numbers, set `metrics.logistic_fit = metrics.logistic_fit_gd_legacy`
(and the same name in any module that imports it) before running. The per-item data for this phase no longer
exist, so it was not refitted.
