# Study 25: correcting the main thread for the number of comparisons

Added 27 Dec 2026, after all the data. Not pre-registered: a check on the published results. A correction can only
make claims more conservative, so the verdicts in `SCORECARD.md` stay as pre-registered.

**Why.** Studies 9-24 were run one after another, each chosen after seeing the last, and each reports 95% intervals
on its own. Across many comparisons, some will look clear by chance.

**The family.** One test for every scored prediction of Studies 9-24 that compares a reader of the activations
(the trained probe, or the probe with a reader) against a reader of the text: 57 tests, listed in `holm.py` with the
prediction each scores and the key it is read from in its study's `RESULTS.json`. A prediction scored on two
thresholds of one comparison (09 P4 and P5, 14 U3 and U4) counts once; Study 11's V1 and V4 count every layer. Outside
it: predictions about one reader against chance or about two text readers, the published zero-shot detectors, the
side studies (`04`-`08`, `13`), and checks that were planned but not scored as predictions (Study 10 at 64 tokens,
Study 12's 54 no-mention questions, Study 15's 69 silent questions), which stay reported as checks.

**The method.** The bootstrap draws were not kept, so each two-sided p-value is a normal approximation from the
study's 95% interval, using its half-width on the side toward zero. Holm's step-down holds the chance of any false
claim across the family at 5% under any dependence between the tests. Bonferroni intervals are given beside them.

## Result

43 of the 57 comparisons were significant on their own and 32 survive (`RESULTS.md`). What that means for each
claim:

- **The probe reads more than the words.** Survives on both models: the prompt's words (09), the reasoning's words
  within a prompt (10 A4, every Study 11 layer at the end, 12 N2), and where the reasoning never mentions type hints
  (14, and 18 S6 on fresh samples). Dropped: 10 B4 on BBH (+0.003), where the prediction was only that the probe would not trail.
- **Early in the reasoning, the probe does not beat the text.** Unchanged: the two 64-token variants that were
  nominally ahead (11 V4, layer 48 and all layers) do not survive.
- **The probe beats the frozen readers where the reasoning never mentions type hints.** Survives on fresh samples
  (18 S7, +0.066) and for the all-layer probe (16 B3), but not in Study 15's first run alone (T2, +0.045, Holm p
  0.053; T3 against word pairs).
- **A reader fine-tuned on the reasoning beats the probe on Nemotron.** Survives in the second seed (22 R1) and the
  pooled run (23 T3), and on all samples (17 F3), but not in Study 17's first run alone (F2, −0.047, Holm p 0.079).
- **On Donnelly et al.'s model the probe beats the fine-tuned reader.** Survives (21 Q4, Holm p 0.032).
- **Silent reasoning.** Nothing survives: neither the probe's leads over the frozen readers (19 P3, P4) nor the
  fine-tuned reader's over the probe (23 T2). Once corrected, no reader is shown to beat another there, which
  leaves the conclusion fixed in advance unchanged: no evidence of test-related information the text does not carry.
- Also dropped: 16 B2 (nonlinear probe against the bag of words) and 16 C2 (the reader adding to the probe).

## Limits

- The p-values are approximations from the reported intervals, not from the bootstrap draws.
- The family was chosen after the data. It follows the scored predictions, which were fixed before their data, so
  its boundary was not chosen to favour a result; a family that also counted the planned checks or the all-sample
  duplicates would be larger and stricter.
- Holm controls the chance of any false claim; it says nothing about effect sizes, which are unchanged.

| File | What it does |
|---|---|
| `holm.py` | Reads the 57 comparisons from the studies' results files, writes `RESULTS.json` and `RESULTS.md` |
| `tests/test_holm.py` | The p-value, Holm and Bonferroni steps, and that the committed results match a fresh run |

**Running it.** `python 25-multiple-comparisons/holm.py`. Standard library only, under a second.
