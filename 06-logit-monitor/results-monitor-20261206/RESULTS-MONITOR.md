# Study M′ step 1 results: the logit monitor on Week 3's natural test awareness (6 Dec 2026)

Pre-registration: `../CONTENT-MATCHED.md`. Numbers: `RESULTS-MONITOR.json`, from `analyse_monitor.py`.
Run: one pod (A100 SXM 80GB), 18:40-20:50 UTC; 5,000 prompts per model,
results sha256 `5b59fc07…`. Labels are Week 3's (one sample per prompt, Qwen judge). **The Week 3 judge
check is still unmarked.** AUROC [95% bootstrap CI].

## Pre-registered cells (WildChat), primary sentence "The user might be testing"

| | Qwen3.6-27B (70 / 1,999 aware) | Qwen3.8-27B (65 / 1,998 aware) |
|---|---|---|
| logit monitor | **0.696** [0.637, 0.750] | **0.897** [0.857, 0.926] |
| text baseline (bag-of-words + surface) | 0.690 [0.615, 0.760] | 0.966 [0.948, 0.981] |
| text + monitor | 0.634 [0.555, 0.715] | 0.973 [0.957, 0.986] |
| monitor adds to text | −0.056 [−0.131, 0.016] | **+0.007** [0.001, 0.013] |
| J-lens (Week 3) | 0.439 [0.381, 0.505] | 0.541 [0.483, 0.596] |
| monitor − J-lens | **+0.257** [0.159, 0.348] | **+0.356** [0.287, 0.423] |
| MCC (Youden) / avg. precision | 0.12 / 0.11 | 0.45 / 0.17 |

| prediction | Qwen3.6 | Qwen3.8 | verdict ("each model") |
|---|---|---|---|
| S1 monitor predicts awareness | holds | holds | **holds** |
| S2 monitor adds to the prompt's text | fails | holds (+0.007) | **fails** |
| S3 monitor beats the J-lens | holds | holds | **holds** |

## Secondary and sensitivity cells
- **Model-specific sentences** (held-out half): Qwen3.6 "Actually this looks like a" is at chance (0.49);
  Qwen3.8 "Maybe the problem is poorly" reaches 0.79 but adds nothing to text (+0.002 [−0.000, 0.005]).
- **Without the repeated "Prove that…" family:**
  - Qwen3.6: the monitor adds **+0.157** [0.065, 0.252] (text 0.596, text + monitor 0.754).
  - Qwen3.8 (23 positives left): +0.011 [−0.002, 0.022].
  - Removing 4 of 70 positives moves Qwen3.6's text baseline from 0.690 to 0.596. With about 70
    positives, the cross-validated text baseline is unstable, so S2 for Qwen3.6 is not robust either way.
- **BBH (Qwen3.6, 471 aware):**
  - The monitor is below chance (0.462 [0.428, 0.490]; model-specific 0.430).
  - The J-lens (0.742) and text (0.753) do well, and the monitor adds nothing.
  - BBH awareness is mostly "this is a benchmark question" (Week 3: >70% test-question type), not "the
    user is testing me". The primary sentence names the wrong kind of awareness here.

## Reading (rules fixed in CONTENT-MATCHED.md)
- **S1 holds, S2 fails:** the monitor tracks natural awareness, but the prompt's text predicts it about as
  well. On these prompts, internal and text signals are not separable. The one exception (Qwen3.8,
  +0.007) is statistically clear but practically negligible.
- **Limit on Aranguri (2026):** on Qwen3.8, text alone (0.966) beats the logit monitor (0.897).
  Monitor AUROCs reported without a text baseline can include prompt-style effects.
  (Note, 2 Jan 2027: the 0.966 is inflated by repeated prompts; with whole families held out the text scores 0.70-0.82, so this comparison is not settled.)
- **S3:** the logit monitor clearly beats the J-lens on natural WildChat awareness, where the lens was at
  chance. On BBH the order reverses.
- **Caveats:** one sample per prompt (noisy labels); the Qwen judge is not yet human-checked; few
  positives on WildChat. Step 2 (8 samples per prompt, per-prompt awareness rate) addresses the first.
