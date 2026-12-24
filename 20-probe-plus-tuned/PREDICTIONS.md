# 20: does the probe add anything to the fine-tuned reader? (pre-registration)

Written 23 Dec 2026, before the two scores were combined. Known when this was written: Studies 14-17's
aggregates, including Study 16's probe plus frozen reader (0.762 on no-mention samples) and Study 17's fine-tuned
reader (0.797) and probe (0.750).

## Question

Study 17's fine-tuned reader of the reasoning beat the trained probe. If the two read the same information, a
combination of them should do no better than the reader alone. If it does better, the activations carry
something the strongest reader of the text missed.

## Data and method

Study 14's samples, labels, questions, folds (5, grouped by question, seed 0) and no-mention rule. The two
out-of-fold scores already computed: Study 14's probe (refitted at the layers Study 14 records) and Study 17's
fine-tuned reader (`oof17.npz`). Combined by a logistic regression on the two scores, fitted out of fold on the
same grouped folds (`10-same-prompt/analyse_same.grouped_cv`, penalty 1.0, as Study 10's text plus probe).
Scored as Study 17: within-question AUC, 95% intervals and paired differences from 2,000 bootstrap resamples of
questions (seed 0).

- **C1:** on no-mention samples, probe plus fine-tuned reader beats the fine-tuned reader.
- **C2:** on all samples, probe plus fine-tuned reader beats the fine-tuned reader.

## Forecast

C1 holds, with a gain under 0.03; least sure. C2 holds, with a small gain.

## Limits, stated now

The reader is one partial fine-tune with one seed (Study 17). The combination is linear in two scores.
