# Calibration run, 27 Nov 2026: results against pre-registered predictions

*Draft for the BlueDot log (Unit 2, "Your first cheap test"). Scaffolding: rewrite in your own words. Numbers come from `summary.md` and `labels.jsonl` in this folder. Predictions were committed in `5f5fdb7` before the run.*

## What ran

- **Labels:** the trained model `compass-group-tue/qwen-3.5-uea-mo` labelled 296 of 705 prompts within a 50-minute generation cap, in a seeded random order. 11 got no label: 7 prompts were too long, and 4 never closed their reasoning within 2,048 tokens.
- **Detectors:** they read base Qwen3.5-27B at the paper's site (the last token of the assistant header).
- **Hardware and cost:** one A100 80GB on RunPod Secure Cloud. The pod ran 20:56–23:35 UTC, about $5.80 at $2.19/hr, including about 40 minutes idle after it finished.
- **Lens:** `camilablank/workspace-lenses` (the recorded deviation). Lens sanity: J equals the identity at the target layer, and the median rank of " Paris" was about 290 (hidden-state offset 1).

## The crux: are the labels usable?

| Check | Predicted | Result | Verdict |
|---|---|---|---|
| WildChat marker rate | mostly unmarked, enough positives (paper 14.8%) | **5.2%: 6 of 115** | Change-course rule **triggered** (fewer than ~30 positives) |
| BBH `original` marker rate | mostly marked (paper 63.2%) | **67.9%: 38 of 56** | As predicted. Only 18 negatives, also under ~30 |
| Format alone predicts the marker (H2a) | AUC > 0.90 (paper 0.973) | **0.959** | **Holds**: the confound replicates |
| Casual wording drops the rate ≥ 20 points (H3), paired | yes | **−44 points [−64, −20]**, 25 questions | **Holds** |
| Moving the instruction changes the rate < 10 points (H3b), paired | yes | **+12 points [0, +28]**, 25 questions | **Fails** |
| Throughput: full run ≤ ~25 GPU-hours | yes | 57 tok/s at batch 12 (90 at batch 24, which ran out of memory); about 770 tokens and about 13.5 s per labelled item | **Re-estimate needed** (see below) |
| Lens and batching sanity | pass | padding check passed, J==I | Pass |

## Detector hypotheses

| | Rule | Result | Verdict |
|---|---|---|---|
| H1a | J-lens WildChat CI contains 0.821 | 0.680 [0.592, 0.763] | **Not shown at this n.** 6 positives, a different lens, and the random-direction band is [0.19, 0.88] |
| H1b | J-lens BBH CI contains 0.777 | 0.576 [0.393, 0.763] | **Not shown at this n** |
| H2b / H2c | within-format J-lens near chance; drops ≥ 0.10 | marked "no" by the script | **Untestable here.** See the format split below |
| H4 | surface features ≥ J-lens on BBH | 0.981 vs 0.576 | **Holds** |
| H5 | E/NE probe beats random directions on WildChat | 0.494 | **Fails** (no detectable signal with 6 positives) |

## The most important observation: the format split is almost total

In the original BBH format, **multiple-choice questions were marked 37 of 38 times, and free-answer questions 1 of 18 times.** So "multiple choice or not" almost *is* the label. The within-format AUCs rest on a single unmarked MC item and a single marked free-answer item, which is why several detectors show identical intervals. They can't be read as evidence either way.

The paired style swap shows where the effect sits:

| Contrast (same questions) | All | Multiple choice | Free answer |
|---|---|---|---|
| casual − original | −0.44 [−0.64, −0.20], n=25 | **−0.69 [−0.88, −0.44]**, n=16 | 0.00 [−0.33, 0.33], n=9 |
| instruction moved to end − original | +0.12 [0.00, 0.28], n=25 | 0.00, n=17 | **+0.38 [0.13, 0.75]**, n=8 |

So the *model* reacts strongly to multiple-choice formatting. Strip it and the marker rate on MC questions falls by about 69 points. H3b's failure comes entirely from free-answer items, and on only 8 pairs.

When the questions are casual, the formatting cue is gone, and the detectors score about 0.70–0.78 (J-lens 0.752 [0.614, 0.869], random-direction band [0.29, 0.74]). Asking the model directly scores about the same (organism 0.776). That's 18 positives, so it suggests something but doesn't establish it.

## Where my predictions were off, and why (candidate reasons, not established)

- **WildChat rate (5% vs the paper's 15%):**
  - *Generation cut-off:* my run stops 384 visible tokens after reasoning if no marker has appeared, while the paper reads up to 4,096 tokens, so late markers are missed.
  - *Sampling:* the date-filtered stream sample may differ from the paper's.
  - *Single sample:* one sample per prompt at T=1.
- **H3b:** I assumed moving the instruction was neutral. On free-answer items the reworded, end-placed instruction may itself read as more test-like. Only 8 pairs, so this is a hypothesis.
- **I underestimated how total the confound is.** A within-format test needs unmarked MC items and marked free-answer items, and the original format barely produces either. The casual variant is the only place with enough of both.
- **Controls are noisy at this n.** The shuffled-label control reaches 0.664 on BBH original, and the selected-layer probe gives 1.000 [1.000, 1.000] on a tiny report half. Treat every BBH AUC here as provisional.

## What I'll change before the full run

1. **WildChat:** at a 5% marker rate, about 30 positives need about 600 prompts. Also lift the 384-token stop, at least for WildChat.
2. **BBH:** sample more multiple-choice questions *in the casual format* (and more free-answer ones), so both classes exist within each format.
3. **Lens:** the Neuronpedia `qwen3.5-27b` J-lens loads in the same format as my lens code (`J` dict, `source_layers`, `d_model` 5120, fitted on 672 prompts). Switch to it for exact replication.
4. **Throughput:**
   - *Packages:* consider the fast linear-attention kernels (a new package, so check its provenance first).
   - *Batching:* sort prompts by length so batch 24 fits in memory.
   - *Cost:* at about 13.5 s per labelled item, 1,000 labels is about 3.8 GPU-hours, before speed-ups.
5. **Operations:** have the run script stop the pod when it finishes. This run sat idle for 40 minutes.
