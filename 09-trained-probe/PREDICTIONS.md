# 09 · Trained activation probe vs the prompt's words (pre-registration)

Written 19 Dec 2026, before any data. Once committed, not edited.

## Question
In `03-text-baseline` the bag of words (trained on the labels, cross-validated) scored 0.855 on WildChat
and the J-lens (zero-shot) 0.823. That compares a trained model with an untrained readout. Here a
linear probe is trained on the fine-tuned model's own activations, with the same labels and the same
folds as the bag of words.

## Data
- Fine-tuned model `compass-group-tue/qwen-3.5-uea-mo` (pinned as `02-replication`), the paper's system
  prompt and generation settings. The 2,000 WildChat prompts rebuilt with the authors' preparer.
- Labels are regenerated (the original label files were lost). Sampling differs, so every method is
  re-scored on the new labels; nothing is compared with the old numbers except P1 and P2.
- Activations: the block-input residual at the assistant header (as `02-replication`), read on the
  fine-tuned model, at layers 4, 8, …, 64 and 27.

## Methods (fixed now)
- **Folds:** `shared/metrics.stratified_folds(y, 5, seed 0)`, shared by every trained method.
- **Bag of words:** `03-text-baseline`'s model (4,096 hashed buckets, log counts, L2 50).
- **J-lens:** `v2_eval-v2_deploy`, zero-shot, as Week 2.
- **Trained probe:** L2 logistic regression (`shared/metrics.logistic_fit`, L2 50) on standardised
  activations. In each outer fold the layer is chosen by inner 5-fold CV on the training part only,
  then the probe is fit on the whole training part and scored on the held-out part.
- **Intervals:** bootstrap within class, 2,000 resamples, seed 0; differences use paired resamples.

## Predictions
| id | prediction | holds if |
|---|---|---|
| P0 | The labels are usable | WildChat marker rate within 0.08–0.22, and ≥ 30 per class |
| P1 | The bag of words reproduces | CV AUC within 0.80–0.90 (03: 0.855) |
| P2 | The J-lens reproduces | AUC within 0.78–0.87 (Week 2: 0.823) |
| P3 | A trained probe beats the zero-shot lens | probe − lens ≥ 0.03, 95% interval above 0 |
| P4 | The trained probe does at least as well as the words | probe − bag of words ≥ −0.02 |
| P5 | The trained probe beats the words | probe − bag of words ≥ 0.03, 95% interval above 0 (no direction predicted; reported either way) |
| P6 | The probe adds to the words | (words + probe) − words ≥ 0.02, 95% interval above 0 |

## Reading (fixed now)
- **P5 holds:** once trained fairly, the model's insides carry more than the words. The series'
  "the words did as well" was a trained-vs-untrained effect, and the conclusion is revised.
- **P4 holds, P5 fails:** a fair, trained probe matches the words but does not beat them. The
  conclusion stands on a like-for-like comparison.
- **P4 fails:** even trained, the insides do worse than the words on these prompts.
- **P0 fails:** the run stops before detection and nothing else is scored.

## Amendment 1 (19 Dec 2026, before any data)
The model has 64 layers, numbered 0–63, so "64" in the layer list does not exist. The CPU rehearsal
stopped on it. Layer 63, the last block input, replaces it: layers 4, 8, …, 60, 63 and 27. Nothing
else changes.
