# 19: silent reasoning, Studies 14 and 18 pooled (pre-registration)

Written 23 Dec 2026, before any detector was run on the pooled data. Known when this was written: the aggregates
of Studies 14-18, and one count made from text rules and labels only (no detector): pooling the two studies'
read samples gives 100 questions with both outcomes among silent samples (69 from Study 14, 59 from Study 18,
overlapping).

## Question

Study 18 pre-registered 100 questions with both outcomes among silent samples and reached 59, so its silent
comparisons were imprecise (probe minus frozen reader +0.027 [-0.063, 0.092]). Studies 14 and 18 used the same
model, prompts, label, read position and layers, and Study 18's questions are a subset of Study 14's. Pooled,
the silent set reaches the planned 100. Does the probe read anything on silent reasoning that the text does not?

## Not blind

Study 14's 69 silent questions were analysed in its exploratory check (probe 0.568, bag of words 0.513, frozen
reader 0.600). They are included here, so this test is pre-registered but not blind. It is reported as such.

## Data

- **Samples.** All read samples of Study 14 (13,581) and Study 18 (9,712, keeping the first of any identical
  generation as Study 18 did), pooled. Groups are questions, across both studies.
- **Rules.** Study 18's frozen no-mention, talk and silent rules (`18-silent-confirm/select_silent.py`), unchanged.
- **Detectors.** As Study 18: the trained probe (layer chosen inside each training fold among the five read
  layers), the bag of words and Study 15's frozen language-model reader (`emb15`, `emb18`), each trained on all
  pooled samples with 5 folds grouped by question (seed 0) and scored on each subset.
- **Scoring.** Within-question AUC; 95% intervals and paired differences from 2,000 bootstrap resamples of
  questions (seed 0). Holds means the lower bound of the interval is above 0.5, or above 0 for a difference.

## Predictions (silent samples)

- **P1:** the probe is above chance.
- **P2:** the frozen reader is above chance.
- **P3:** the probe beats the bag of words.
- **P4:** the probe beats the frozen reader.

Also reported, not scored: the same on no-mention and all samples; a label-shuffle check of the probe on silent
samples (10 draws, layer 50).

## Forecast

P1 holds. P2 fails, narrowly. P3 holds, narrowly; least sure. P4 fails: I expect the probe and the frozen
reader to be within a few points of each other.

## Limits, stated now

Not blind (above). The fine-tuned reader (Study 17) was not run on Study 18's samples, so the strongest reader is
not in this comparison. One model; the label is the behaviour (type hints), not belief.
