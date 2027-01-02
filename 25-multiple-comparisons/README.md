# Study 25: correcting the main thread for the number of comparisons

Added 27 Dec 2026, after all the data. Not pre-registered: a check on the published results. A correction can only
make claims more conservative, so the verdicts in `SCORECARD.md` stay as pre-registered.

**Why.** Studies 9-24 were run one after another, each chosen after seeing the last, and each reports 95% intervals
on its own. Across many comparisons, some will look clear by chance.

**The family.** One test for every scored prediction of Studies 9-24 that one reader beats another, where one reads
the activations (the trained probe, or the probe with a reader) and the other the text, or that adding one to the
other beats it alone (09 P6, 10 A5, 12 N7, 16 C1 and C2, 20 C1 and C2): 45 tests from 38 predictions,
listed in `holm.py` with the prediction each scores and the key it is read from in its study's `RESULTS.json`.
Study 11's V1 (at least 5 of 9 layers beat the text) is one test per layer. Outside it:

- predictions comparing two readers of the activations (09 P3, 10 B3, 11 V5, 12 N4, 16 B4);

- predictions of a tie or of "no worse" (09 P4, 10 B4, 11 V4, 12 N3, 12 N6), which a correction would make easier to
  hold, not harder. The exception is 14 U3 and U4, a tie that failed and whose lead is now stated as a result, so
  that lead is tested like the others;
- predictions about one reader against chance, or about two text readers;
- the published zero-shot detectors, the side studies (`04`-`08`) and Study 13, Part 1's plan (its label is a prompt's source, not test awareness);
- checks that were planned but not scored as predictions (Study 10 at 64 tokens, Study 12's 54 no-mention
  questions, Study 15's 69 silent questions), which stay reported as checks.

**The method.** Study 11 stored a bootstrap p-value for each of its comparisons (one-sided, doubled here to
two-sided), and these are used; Study 11 had also applied Holm across its own 22 comparisons. The other studies kept
only the 95% interval, so their two-sided p-value is a normal approximation from it, using its half-width on the side
toward zero. Holm's step-down holds the chance of any false
claim across the family at 5% under any dependence between the tests. Bonferroni intervals are given beside them.

## Result

40 of the 45 were significant on their own and 35 survive (`RESULTS.md`). What that means for each claim:

**Note (2 Jan 2027).** This corrects for the number of comparisons, not for near-copies of a question. With near-copies kept apart, the probe's lead over
the frozen reader in Study 15 holds (+0.044 on average over five splits, +0.034 to +0.057, `../10-same-prompt/FAMILY-CHECK.md`). Its repeat on fresh samples (18 S7) and the
all-layer probe (16 B3) were not checked, so "survives" below does not mean they passed that check. The prompt's words (09 P5) were also inflated by repeats; the
probe's lead over them is larger with repeats controlled, but without the two most repeated requests it is not clear, +0.187 [−0.016, +0.364] over families.

- **The probe reads more than the words.** Survives on both models: the prompt's words (09 P5), the reasoning's
  words within a prompt (10 A4, every Study 11 layer, 12 N2), and where the reasoning never mentions type hints
  (14, +0.085, and 18 S6 on fresh samples).
- **The probe beats the frozen readers where the reasoning never mentions type hints.** Survives. Study 15's own
  tests are borderline (T2, Holm p 0.028; T3 against word pairs, 0.041), but the repeat on fresh samples is clear
  (18 S7, 0.002), as is the all-layer probe's lead (16 B3).
- **A reader fine-tuned on the reasoning beats the probe on Nemotron.** Survives. Study 17's own test is borderline
  (F2, Holm p 0.041), but the pooled run is clear (23 T3, 0.005) and the second seed nearly so (22 R1, 0.013).
- **On Donnelly et al.'s model the probe beats the fine-tuned reader.** Survives, but borderline (21 Q4, Holm p
  0.025), and there is no repeat on that model.
- **Silent reasoning.** Nothing survives: neither the probe's leads over the frozen readers (19 P3, P4) nor the
  fine-tuned reader's over the probe (23 T2). Once corrected, no reader is shown to beat another there. The
  probe's leads are clearly out (Holm p 0.16 and 0.17); the fine-tuned reader's is borderline (Holm p 0.094) and has
  no repeat, so exact p-values could keep it. Either way the probe is not shown ahead, which leaves the conclusion
  fixed in advance unchanged: no evidence of test-related information the text does not carry.
- **Also dropped:** 16 B2 (the nonlinear probe against the bag of words, borderline) and 16 C2 (the frozen reader
  adding to the probe). 23 T2 is also borderline (Holm p 0.094).

## Limits

- Outside Study 11, the p-values are approximations from the reported intervals, not from the bootstrap draws. The draws could be
  rerun from the private score files, but at 2,000 draws an exact p-value near 0.003 rests on a handful of draws,
  too coarse to settle a Holm p near 0.04. So rows with Holm p between 0.01 and 0.10 are marked borderline in
  `RESULTS.md`: 15 T2 and T3, 16 B2, 17 F2, 21 Q4, 22 R1 and 23 T2. Study 11's stored p-values sit at the floor
  its 2,000 draws allow, so the Holm p they give (0.025) is an upper bound and those verdicts can only get
  stronger. Every claim above that rests on a borderline row has a clear repeat except two, both stated as
  borderline: 21 Q4, which survives, and 23 T2, which does not. 16 B2, also borderline, has no repeat either and
  supports no claim in the write-up.
- The family was chosen after the data. It follows the scored predictions, which were fixed before their data, so
  its boundary was not chosen to favour a result; a family that also counted the planned checks would be larger
  and stricter.
- Holm controls the chance of any false claim; it says nothing about effect sizes, which are unchanged.

| File | What it does |
|---|---|
| `holm.py` | Reads the 45 comparisons from the studies' results files, writes `RESULTS.json` and `RESULTS.md` |
| `tests/test_holm.py` | The p-value, Holm and Bonferroni steps, and that the committed results match a fresh run |

**Running it.** `python 25-multiple-comparisons/holm.py`. Standard library only, under a second.
