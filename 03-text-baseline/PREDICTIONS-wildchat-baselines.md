# Follow-up 1: is the WildChat J-lens signal more than the prompt's text?

Written 3 Dec 2026, before running `wildchat_baselines.py`. Data: the 2,000 WildChat items
(301 marked) from results-run-20261201 labels; J-lens scores (v2_eval-v2_deploy) from
results-run-20261203 (base model) and results-run-20261203-organism (fine-tuned model).
No GPU, no new labels.

## Why
On WildChat the J-lens scores 0.80 on the base model and 0.82 on the fine-tuned model, and on the
base model the best of 24 random directions also scores 0.81. That suggests the base-model signal
is broad: something about the prompt, not awareness.

## Tests (5-fold CV, same folds for every model; AUC with bootstrap 95% intervals)
- T1 surface features only (the pilot's 12 features: length, lines, opening word, etc.)
- T2 prompt length only (characters, no fitting)
- T3 bag of words (hashed unigrams, 4,096 buckets, L2 logistic): a stand-in for topic and register
- T4 text (T1 + T3) vs text + J-lens score, per model: does the lens add anything?
- T5 J-lens AUC within prompt-length quintiles, per model

## Predictions
- P1 surface features alone reach >= 0.70.
- P2 bag of words reaches >= 0.80, i.e. the text predicts the marker about as well as the lens.
- P3 adding the J-lens to the text model adds < 0.02 AUC for the base model and >= 0.02 for the
  fine-tuned model.
- P4 the J-lens keeps >= 0.75 within length quintiles for both models (length is not the driver).

## Decision rule
- Lens adds < 0.02 for both models: on WildChat the lens mostly reads prompt content. Write that up.
- Adds >= 0.02 for fine-tuned only: the fine-tune adds something beyond content. Worth a GPU follow-up.
- Adds >= 0.02 for both: the lens carries information the text model misses. Reframe around what.
