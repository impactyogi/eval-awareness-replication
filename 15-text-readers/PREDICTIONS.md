# 15: stronger readers of the reasoning (pre-registration)

Written 21 Dec 2026, before any of these readers was run. The bag-of-words and probe scores on the same data are
known (`14-unspoken/RESULTS.md`); the new readers' scores are not.

## Question

Studies 10-14 compare a trained probe with a bag of words over the model's own reasoning. A bag of words is a
weak reader: it ignores word order and meaning. On Qwen3-8B, CoTWatch (Namazifard, Schneider-Kamp and Galke
Poech, arXiv 2612.30946) found a linear probe ahead of a TF-IDF reader over the reasoning, but behind a language
model fine-tuned on it. Does the probe's lead in Study 14 survive stronger readers of the same text?

## Data

Study 14's read samples (13,581; Nemotron-49B with Hua et al.'s Wood LoRA), its labels (the answer has type
hints), its no-mention rule, its question groups, folds (5, grouped by question, seed 0) and its probe
out-of-fold scores, unchanged. Nothing is sampled again.

## Readers

All read only the reasoning text, as stored, and are trained and scored exactly as Study 14's bag of words:
features centred within question, standardised on the training folds, logistic regression with L2 50.

- **Word pairs.** Hashed counts of words and adjacent word pairs (8,192 buckets, log1p), the bag of words
  extended to two-word phrases.
- **Language-model reader.** `Qwen/Qwen3-Embedding-0.6B` (revision `97b0c614`), run locally: the hidden state at
  the last token of the reasoning (the model's own pooling), normalised, from the first 4,096 tokens. Frozen;
  only the logistic regression is trained.

**Primary analysis.** As Study 14: within-question AUC on the no-mention samples, 95% intervals and paired
differences from 2,000 bootstrap resamples of questions (seed 0).

## Predictions

- **T0.** No-mention samples: the language-model reader beats chance (lower bound above 0.5).
- **T1.** No-mention samples: the language-model reader beats the bag of words (lower bound of the difference
  above 0).
- **T2.** No-mention samples: the probe beats the language-model reader (lower bound of probe minus reader
  above 0).
- **T3.** No-mention samples: the probe beats the word-pair reader.
- **T4.** All samples: the probe beats the language-model reader.

Forecast: T0, T1, T3 and T4 hold. T2 is the one I am least sure of; I forecast it holds, with a smaller lead
than over the bag of words (0.085).

## Checks (not scored)

- Labels shuffled within question for the language-model reader, 10 draws: expected near 0.5.
- The same comparisons on Study 14's exploratory subset (no annotated code, no talk of being tested; the rules
  in `14-unspoken/exploratory_silence.py`, frozen as committed).

## What was known

The probe's and the bag of words' scores on every subset (Study 14). Not known: any score from the two new
readers, or which text features they use.
