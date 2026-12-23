# 22: a second seed for the fine-tuned reader (pre-registration)

Written 23 Dec 2026, before the reader was trained again. Known when this was written: Study 17's results.

## Question

Study 17's fine-tuned reader beat the probe by 0.047 [0.016, 0.076] on no-mention samples, from one training run.
Part 6 names a second seed as the first next step. Does the result hold with a different seed?

## Method

Study 17 unchanged (data, folds, settings, `17-tuned-reader/tune_reader.py`), except the seed for the head's
initialisation and the sample order: 1 instead of 0. Scored as Study 17.

- **R1:** on no-mention samples, the second-seed reader beats the probe.
- **R2:** on no-mention samples, the two seeds' AUCs differ by at most 0.02.

## Forecast

R1 holds. R2 holds; least sure.

## Limits, stated now

Two seeds give a first look at run-to-run spread, not a measure of it. The same partial fine-tune as Study 17.
