# Study 25: correcting the main thread for the number of comparisons

Added 27 Dec 2026, after all the data. Not pre-registered: a check on the published results. A correction can only
make claims more conservative, so the verdicts in `SCORECARD.md` stay as pre-registered.

**Why.** Studies 9-24 were run one after another, each chosen after seeing the last, and each reports 95% intervals
on its own. Across many comparisons, some will look clear by chance.

**The family.** Every pre-registered comparison of the main thread that sets a reader of the activations (the trained
probe, or the probe with a reader) against a reader of the text: 26 tests, listed in `holm.py` with the key each is
read from in its study's `RESULTS.json`. Comparisons between two text readers, the published zero-shot detectors and
the side studies (`04`-`08`, `13`) are outside it.

**The method.** The bootstrap draws were not kept, so each two-sided p-value is a normal approximation from the
study's 95% interval, using its half-width on the side toward zero. Holm's step-down holds the chance of any false
claim across the family at 5% under any dependence between the tests. Bonferroni intervals are given beside them.

## Result

16 of the 20 comparisons that were significant on their own survive (`RESULTS.md`). The four that do not:

- Study 12, the probe against a bag of words where the reasoning never mentions type hints (54 questions), already
  superseded by Study 14's 194 questions, which survives.
- Study 19, the probe's leads over the bag of words and the frozen reader on silent reasoning (100 questions).
- Study 23, the fine-tuned reader's lead over the probe on the same silent reasoning.

Every lead on reasoning that never mentions type hints survives, including the fine-tuned reader's over the probe
(Studies 17, 22 and 23) and the probe's over the reader on Donnelly et al.'s model (Study 21). On reasoning also
silent about being tested, once corrected, no reader is shown to beat another. That leaves the conclusion fixed in
advance unchanged: no evidence of test-related information the text does not carry.

## Limits

- The p-values are approximations from the reported intervals, not from the bootstrap draws.
- The family was chosen after the data. It includes every activation-against-text comparison of the main thread,
  so it was not chosen to favour a result, but the choice of boundary is mine.
- Holm controls the chance of any false claim; it says nothing about effect sizes, which are unchanged.

| File | What it does |
|---|---|
| `holm.py` | Reads the 26 comparisons from the studies' results files, writes `RESULTS.json` and `RESULTS.md` |
| `tests/test_holm.py` | The p-value, Holm and Bonferroni steps, and that the committed results match a fresh run |

**Running it.** `python 25-multiple-comparisons/holm.py`. Standard library only, under a second.
