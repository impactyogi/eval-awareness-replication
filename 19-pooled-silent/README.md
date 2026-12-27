# 19-pooled-silent

Study 18's silent comparison on Studies 14 and 18 pooled, run locally from data already collected. Study 18 planned
100 questions with both outcomes among silent samples (reasoning that never mentions type hints, never talks of being
tested and shows no annotated code) and reached 59; pooled with Study 14's samples of the same questions, model,
prompts, label and layers, the silent set reaches 100. The rules are Study 18's, unchanged.

**Not blind.** 69 of the silent questions come from Study 14 and were analysed in its exploratory check. The pooled
count (100) was made from text rules and labels only before `PREDICTIONS.md` was written; no detector was run on the
pooled data before then.

**Result** (`RESULTS.md`). All four predictions held; my forecast was right for two. *Added 27 Dec 2026:* the two leads,
P3 and P4, do not survive the Holm correction across the main thread ([`25-multiple-comparisons`](../25-multiple-comparisons/RESULTS.md)), so once corrected the probe is not
shown to beat the text readers on silent reasoning.

- **Silent reasoning** (100 questions, 4,621 samples). The trained probe scores 0.630 [0.596, 0.671] (P1 holds). The
  frozen language-model reader, 0.568 [0.518, 0.631], is above chance, narrowly (P2 holds, against my forecast). The
  probe beats the bag of words by 0.063 [0.010, 0.115] (P3) and the frozen reader by 0.062 [0.008, 0.106] (P4 holds,
  against my forecast of a tie). With labels shuffled within question (layer 50, 10 draws) the probe scores 0.499
  (range 0.469-0.526).
- **No-mention reasoning** (243 questions). The probe leads the bag of words by 0.092 and the frozen reader by 0.075,
  as in Studies 14-18.

So on reasoning that is silent about type hints and about being tested, the probe reads something the frozen text
readers do not, though not once corrected for the number of comparisons (Study 25). The margins are small (lower bounds near zero), the test is not blind, and the fine-tuned reader
(Study 17), which beat the probe on no-mention samples, was not run on Study 18's samples and so is not in this
comparison.

After code review, `analyse_pooled.py` was changed to drop repeated generations across the two runs and to check
both runs' gates and completeness before scoring. Neither changes the inputs (0 repeated generations, gates passed; checked with
`first_of_identical` and `load18` on the same data), so `RESULTS.md` was re-rendered from the same run's results
with the new count added.

**Run check** (exploratory, added after review). The two runs were sampled separately, and on the 79 silent questions
with samples from both, type hints were more common in Study 18's (29% against 21%). If the activations also shifted
between runs, a probe could read the run rather than the label. Run membership alone predicts the label within question
at 0.522 [0.491, 0.556] on silent samples, so reading the run cannot by itself give the probe's 0.630. Scored within
each (question, run) group (`RUN-CHECK.md`, 128 groups with both outcomes, resampling whole questions), where reading
the run gains nothing, the probe scores 0.633 [0.600, 0.673] and still beats the bag of words by 0.066 [0.016, 0.114].
Its lead over the frozen reader is about the same (0.058) but its interval now just includes zero [-0.0005, 0.105]. So
the run explains neither lead, but the lead over the frozen reader is borderline on this check.

| File | What it does |
|---|---|
| `analyse_pooled.py` | Local, numpy: pools the two runs, then Study 18's detectors, subsets, verdicts and shuffle check |
| `run_check.py` | Local, numpy, exploratory: the same scores within each (question, run) group; writes `RUN-CHECK.md` |

**Running it.** `python analyse_pooled.py --run14 <Study 14 run> --emb14 <Study 15 emb.npz> --run18 <Study 18 run>
--emb18 <Study 18 emb.npz>`. About two hours on a laptop; `run_check.py` takes the same arguments and time.
