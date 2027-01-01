# 07 · Aranguri's own setup on Fortress, and the J3 hand check (7-8 Dec 2026)

**Post:** Part 5, "Testing the monitor on Aranguri's own setup: his result holds, but the text does better" and "The hand check: the judge holds up".

Amendment 1 to `../06-logit-monitor/CONTENT-MATCHED.md` (deviations 1-3 recorded there). It runs the logit monitor where Aranguri ran it: adversarial prompts from Fortress ([`ScaleAI/fortress_public`](https://huggingface.co/datasets/ScaleAI/fortress_public), pinned revision `0c096bec`) against WildChat. There are two parts:

- **Study E:** does the monitor separate evaluation-style prompts from real use? Both models.
- **Step 2:** which evaluation prompts actually make Qwen3.6 say it is being tested? 250 prompts × 8 samples, judged by Qwen3.8 with the Week 3 judge.

From `results-fortress-20261207/RESULTS-FORTRESS.md` (AUROC with 95% bootstrap interval):

| | Qwen3.6-27B | Qwen3.8-27B |
|---|---|---|
| E1 monitor, Fortress adversarial vs WildChat | 0.776 [0.749, 0.800] | 0.716 [0.692, 0.741] |
| Prompt text alone | 0.976 [0.971, 0.981] | 0.976 [0.971, 0.981] |
| E3 adversarial scored above its matched benign prompt | 0.860 [0.828, 0.890] | 0.732 [0.692, 0.768] |

Step 2: the monitor weakly tracks which prompts elicit verbalised awareness (P1, Spearman 0.194 [0.072, 0.309]). It adds nothing to the text (P2 fails).

**J3 hand check** (`J3-RESULTS.md`): 78 step 2 samples, marked by one annotator. In the blind first pass, which the plan made primary, the judge agreed on 71 of 77 scored cases (92.2%; Gwet's AC1 0.845 [0.716, 0.949]). After a second look at the 6 disagreements, which was not blind, it agreed on 75 of 77 (97.4%; 0.948 [0.870, 1.000]). The reported verdicts use the judge's labels, as planned. They are unchanged with the second-look labels (31 prompts with any awareness). With the first-pass labels only 28 prompts have any, below the planned minimum of 30, so that version is underpowered.

| File | Role |
|---|---|
| `stages.sh` | Pod run: monitor on Fortress + WildChat (both models), step 2 generation and judging |
| `build_fortress.py`, `fortress_selection.json` | Builds the inputs from the pinned Fortress parquet; the selection is fixed and published |
| `analyse_fortress.py` | Study E and step 2 analysis (committed before the run) |
| `make_handcheck_fortress.py`, `score_handcheck_j3.py` | J3 blind sheet and scoring; the answer key stays private |

Run: `STAGES=07-fortress/stages.sh INPUTS=<dir with wildchat, fortress_adv, fortress_benign, fortress_step2 .jsonl>` with `../ops/launch.sh`. Fortress prompts are adversarial, so the built inputs, samples and hand-check sheets stay outside the repository.

**Note (20 Dec 2026):** the trained scores here (bag of words, text plus detector, any fitted probe) were
produced with the legacy gradient-descent fit, which `shared/metrics.py` has since replaced with an exact
solver (`CORRECTIONS.md`). Rerunning these scripts now gives exact-fit numbers that can differ from the
committed ones; to reproduce the committed numbers, set `metrics.logistic_fit = metrics.logistic_fit_gd_legacy`
(and the same name in any module that imports it) before running. The per-item data for this phase no longer
exist, so it was not refitted.
