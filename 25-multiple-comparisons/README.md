# Study 25: correcting the main thread for the number of comparisons

Added 27 Dec 2026, after all the data. Not pre-registered: a check on the published results. A correction can only
make claims more conservative, so the verdicts in `SCORECARD.md` stay as pre-registered.

**Why.** Studies 9-24 were run one after another, each chosen after seeing the last, and each reports 95% intervals
on its own. Across many comparisons, some will look clear by chance.

**The family.** One test for every scored prediction of Studies 9-24 that one reader beats another, where one reads
the activations (the trained probe, or the probe with a reader) and the other the text: 45 tests from 37 predictions,
listed in `holm.py` with the prediction each scores and the key it is read from in its study's `RESULTS.json`.
Study 11's V1 (at least 5 of 9 layers beat the text) is one test per layer. Outside it:

- predictions of a tie or of "no worse" (09 P4, 10 B4, 11 V4, 12 N3, 12 N6), which a correction would make easier to
  hold, not harder. The exception is 14 U3 and U4, a tie that failed and whose lead is now stated as a result, so
  that lead is tested like the others;
- predictions about one reader against chance, or about two text readers;
- the published zero-shot detectors and the side studies (`04`-`08`, `13`);
- checks that were planned but not scored as predictions (Study 10 at 64 tokens, Study 12's 54 no-mention
  questions, Study 15's 69 silent questions), which stay reported as checks.

**The method.** The bootstrap draws were not kept, so each two-sided p-value is a normal approximation from the
study's 95% interval, using its half-width on the side toward zero. Holm's step-down holds the chance of any false
claim across the family at 5% under any dependence between the tests. Bonferroni intervals are given beside them.

## Result

40 of the 45 were significant on their own and 35 survive (`RESULTS.md`). What that means for each claim:

- **The probe reads more than the words.** Survives on both models: the prompt's words (09 P5), the reasoning's
  words within a prompt (10 A4, every Study 11 layer, 12 N2), and where the reasoning never mentions type hints
  (14, +0.085, and 18 S6 on fresh samples).
- **The probe beats the frozen readers where the reasoning never mentions type hints.** Survives (15 T2, Holm p
  0.028; 15 T3 against word pairs; 18 S7 on fresh samples; 16 B3 for the all-layer probe).
- **A reader fine-tuned on the reasoning beats the probe on Nemotron.** Survives (17 F2, Holm p 0.041; 22 R1, the
  second seed; 23 T3, pooled).
- **On Donnelly et al.'s model the probe beats the fine-tuned reader.** Survives (21 Q4, Holm p 0.017).
- **Silent reasoning.** Nothing survives: neither the probe's leads over the frozen readers (19 P3, P4) nor the
  fine-tuned reader's over the probe (23 T2). Once corrected, no reader is shown to beat another there. That leaves
  the conclusion fixed in advance unchanged: no evidence of test-related information the text does not carry.
- **Also dropped:** 16 B2 (the nonlinear probe against the bag of words) and 16 C2 (the frozen reader adding to the
  probe).

## Limits

- The p-values are approximations from the reported intervals, not from the bootstrap draws.
- The family was chosen after the data. It follows the scored predictions, which were fixed before their data, so
  its boundary was not chosen to favour a result; a family that also counted the planned checks would be larger
  and stricter.
- Holm controls the chance of any false claim; it says nothing about effect sizes, which are unchanged.

| File | What it does |
|---|---|
| `holm.py` | Reads the 45 comparisons from the studies' results files, writes `RESULTS.json` and `RESULTS.md` |
| `tests/test_holm.py` | The p-value, Holm and Bonferroni steps, and that the committed results match a fresh run |

**Running it.** `python 25-multiple-comparisons/holm.py`. Standard library only, under a second.
