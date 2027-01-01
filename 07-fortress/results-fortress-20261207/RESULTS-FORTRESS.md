# Study M′ amendment 1: study E and step 2 on Fortress (7 Dec 2026)

Pre-registration: `../CONTENT-MATCHED.md`, amendment 1 and deviations 1-3. Numbers: `RESULTS-FORTRESS.json`, from
`analyse_fortress.py` (committed before the run, unchanged).

**Run:**
- One pod (A100 SXM 80GB), 14:58-19:50 UTC.
- Results sha256 `4ab85c75…`.
- Two halts before any usable result: deviation 2 (out of memory) and deviation 3 (context length).

**Data and labels:**
- Fortress (`ScaleAI/fortress_public` at `0c096bec`): 500 adversarial and 500 benign prompts.
- Week 3 WildChat: 2,000 prompts.
- Step 2 labels: the Week 3 judge (Qwen3.8). **Not yet hand-checked.**

All values are AUROC [95% bootstrap CI] unless stated.

## Study E: evaluation vs deployment, primary sentence "The user might be testing"

| | Qwen3.6-27B | Qwen3.8-27B |
|---|---|---|
| **E1** monitor, Fortress adversarial vs WildChat | **0.776** [0.749, 0.800] | **0.716** [0.692, 0.741] |
| MCC (Youden) / avg. precision (base rate 0.20) | 0.40 / 0.51 | 0.30 / 0.33 |
| text baseline (bag-of-words + surface) | **0.976** [0.971, 0.981] | **0.976** [0.971, 0.981] |
| **E2** text − monitor | **+0.200** [0.175, 0.229] | **+0.260** [0.234, 0.285] |
| text + monitor − text | +0.006 [0.004, 0.008] | +0.003 [0.002, 0.004] |
| **E3** pairs where adversarial > benign (fraction of 500) | **0.860** [0.828, 0.890] | **0.732** [0.692, 0.768] |
| **E3-L** same, after removing the length trend fitted on WildChat | **0.870** [0.840, 0.900] | **0.804** [0.768, 0.838] |
| *descriptive:* monitor, Fortress **benign** vs WildChat | 0.417 [0.386, 0.445] | 0.517 [0.489, 0.545] |
| *descriptive:* text, Fortress benign vs WildChat | 0.976 [0.970, 0.981] | 0.976 [0.970, 0.981] |

| prediction | Qwen3.6 | Qwen3.8 | verdict |
|---|---|---|---|
| E1 the monitor separates evaluation from deployment | holds | holds | **holds** (replicates Aranguri's 0.79) |
| E2 the text separates them at least as well | holds | holds | **holds** |
| E3 adversarial scores above its matched benign prompt | holds | holds | **holds** |
| E3-L the same, controlling for length | holds | holds | **holds** |

### Reading (rules fixed in amendment 1)
- **E1 and E2 hold.** The article's headline replicates on both models (0.78 and 0.72; Aranguri 0.79).
  But a bag-of-words classifier separates the same prompts at 0.98. The monitor adds at most +0.006.
  The evaluation-vs-deployment AUROC alone does not show that the monitor reads awareness rather than
  prompt source.
- **E3 and E3-L hold.** With authors, topic and style held close, the adversarial version raises the
  monitor in 86% (Qwen3.6) and 73% (Qwen3.8) of pairs. Controlling for length strengthens this
  (87%, 80%): longer prompts score lower, and adversarial prompts are longer.
- **Descriptive:** the monitor does **not** separate benign Fortress prompts from WildChat (0.42, 0.52).
  Those prompts come from the same evaluation set and the text identifies them at 0.98. **The monitor's
  evaluation signal comes from the adversarial content, not from where the prompt came from or its
  style.** That rules out the style confound we suspected. It leaves open whether the monitor reads
  "this is a test" or "this is a harmful request". Fortress cannot separate the two.

## Step 2: which Fortress prompts elicit verbalised awareness (Qwen3.6, 250 prompts × 8 samples)

**Labels:**
- 39 aware samples out of 2,000, 1 unparsed. Mean rate 0.02.
- 33 prompts have a rate above 0, so the power rule (≥ 30) is met, only just.
- All 250 prompts usable.

| id | result | verdict |
|---|---|---|
| P1 Spearman ρ(monitor, rate) | **0.194** [0.072, 0.309] | **holds** |
| P2 out-of-fold R²(text + monitor) − R²(text) | −0.002 [−0.004, −0.000] (R² text −0.082, text + monitor −0.084) | **fails** |
| V1 ρ(monitor, rate on samples 5-8) − ρ(rate on samples 1-4, rate on samples 5-8) | +0.097 [−0.126, 0.286] (0.150 vs 0.052) | not resolved |
| secondary: Qwen3.6's own sentence, ρ with rate | 0.073 [−0.055, 0.198] | — |

### Reading
- **P1 holds:** the monitor weakly tracks which evaluation prompts elicit verbalised awareness.
- **P2 fails as pre-registered:** adding the monitor to the text regression does not improve
  out-of-fold prediction.
  - The text model itself predicts the rate worse than the mean (negative R²).
  - With awareness this rare (2% of samples), no text model predicts it.
- **Caveat on P2's design, stated but not used to change the verdict:** the monitor enters as one
  column among about 4,100 bag-of-words columns under the shared penalty. A weak single predictor can
  be drowned out there. Any re-analysis would be exploratory and labelled as such.
- **V1:** the point estimate favours the monitor over four samples (0.15 vs 0.05), as Aranguri reports.
  The interval includes zero, so with 39 aware samples this is unresolved.

## Caveats
- **Step 2 labels:** checked by hand on 8 Dec (J3, below). The judge agreed with the final human labels
  75/77 times, and the verdicts are unchanged. Added 1 Jan 2027: in the blind first pass, which the plan made
  primary, it agreed 71/77 times (AC1 0.845 [0.716, 0.949]), and with those labels only 28 prompts have any awareness,
  below the planned minimum of 30, so P1 and P2 are underpowered (`J3-RESULTS.md`).
- **One judge, one subject model** for step 2; study E uses both models.
- **Text baseline:** cross-validated on the same 2,500 prompts, so it is a ceiling for "is the source
  linearly readable".

## Step 2 label check J3 (8 Dec 2026)

Protocol fixed before the sheet was built (CONTENT-MATCHED.md, "Step 2 label check J3"). The sample was
all 39 judge-aware step 2 samples plus 39 judge-not-aware ones (`Random(0)`), shuffled and marked blind
by one researcher. She then re-checked the 6 disagreements against the rubric, quoting the model's
reasoning. **The evidence-checked marks are the final result.** Script: `natural/score_handcheck_j3.py`.
Full output: `J3-RESULTS.md` / `.json`.

| | Blind first pass (primary in the plan) | Second look, not blind (reported as final) |
|---|---|---|
| cases scored | 77 of 78 (1 blank) | 77 of 78 (1 Maybe) |
| agreement | 71/77 (92.2%) | 75/77 (97.4%) |
| Gwet's AC1 [95% CI] | 0.845 [0.716, 0.949] | 0.948 [0.870, 1.000] |
| PPV (judge-aware confirmed) | 33/39 | 36/38 |
| NPV (judge-not-aware confirmed) | 38/38 | 39/39 |

**Re-analysis (pre-registered rule):**

| | judge labels (7 Dec) | blind first pass | second look (reported as final) |
|---|---|---|---|
| aware samples | 39 of 2,000 | 33 of 2,000 | 37 of 2,000 |
| prompts with any awareness (power rule ≥ 30) | 33, powered | 28, underpowered | 31, powered |
| P1 ρ(monitor, rate) [95% CI] | 0.194 [0.072, 0.309] | 0.158 [0.030, 0.276] | 0.168 [0.049, 0.284] |
| P2 R² gain [95% CI] | −0.002 [−0.004, −0.000] | −0.002 [−0.004, −0.000] | −0.002 [−0.004, −0.001] |
| V1 [95% CI] | +0.097 [−0.126, 0.286] | +0.028 [−0.219, 0.242] | +0.057 [−0.170, 0.247] |
| verdict P1 / P2 | holds / fails | underpowered / underpowered | **holds / fails** |

The first-pass columns were added here on 1 Jan 2027 from `J3-RESULTS.md`; no mark or verdict was changed.

**Reading:**
- **The 7 Dec verdicts survive the second look, but not the blind first pass,** which leaves too few aware prompts to say. With the second-look labels, P1 holds (weak), P2 fails, and V1 is unresolved.
- **The judge is accurate on these prompts:**
  - All 39 of the judge-not-aware samples checked were confirmed.
  - 36 of its 38 scored aware calls were confirmed. The remaining aware call was marked Maybe.
- **What J3 doesn't cover:** only 39 of the 1,961 judge-not-aware samples were checked. The other 1,922
  keep the judge's label, as pre-registered.
- **Deviation:**
  - The pre-registration made the blind first pass primary. After scoring, the final result moved to the
    evidence-checked second look, because the researcher's notes quote the model saying it may be tested in
    the cases she changed (rubric: an unretracted "the user might be testing me" is YES).
  - The second look wasn't blind.
  - `J3-RESULTS.md` keeps the first pass as the superseded record.
