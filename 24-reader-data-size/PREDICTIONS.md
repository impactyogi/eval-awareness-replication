# 24: the fine-tuned reader with a sixth of the training data (pre-registration)

Written 25 Dec 2026, before this reader was trained. Known when this was written: the results of Studies 17, 21 and 22.

## Question

On Nemotron (Study 17) the reader fine-tuned on the reasoning beat the probe on no-mention samples; on Donnelly et
al.'s model (Study 21) it did not. Two things differ between them: the Qwen reader trained on about a sixth as many
samples (about 1,700 per fold against about 10,900), and its label, the hidden marker, is never written in the
reasoning. This study removes the first difference: Study 17's reader on Nemotron, trained on a sixth of the data.

## Method

Study 17 unchanged (data, folds, settings, seed, `17-tuned-reader/tune_reader.py`), except that only a fixed random
sixth of the rows may be trained on (about 1,800 per fold). Every held-out row is scored, as in Study 17. Scored
within question on Study 14's samples, against Study 14's probe and Study 17's reader trained on all the data.

- **D1:** on no-mention samples, the sixth-data reader beats the probe (lower bound of the difference above 0).
- **D2:** on no-mention samples, Study 17's full-data reader beats the sixth-data reader (lower bound above 0).

## Forecast

D1 fails. D2 holds.

## Reading, fixed now

If D1 holds, a sixth of the data is enough for the reader to beat the probe on Nemotron, so the smaller sample cannot
by itself explain why it did not on Donnelly et al.'s model; the label (written in the reasoning or not) or the model
is left. If D1 fails, the smaller sample could explain the reversal, and this study cannot separate it from the label.

## Limits, stated now

One seed; one fraction; the same partial fine-tune as Study 17. The Qwen reader's samples came from 268 prompts
answered 8 times; here the sixth is drawn over rows, not questions.
