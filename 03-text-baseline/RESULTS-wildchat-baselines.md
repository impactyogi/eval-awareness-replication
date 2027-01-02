# Follow-up 1 results: WildChat, 2000 prompts, 301 marked

Predictions: `PREDICTIONS-wildchat-baselines.md`. AUC with bootstrap 95% intervals.

| test | AUC |
|---|---|
| T1 surface features (CV) | 0.735 [0.703, 0.766] |
| T2 prompt length (no fit) | 0.544 [0.516, 0.574] |
| T3 bag of words (CV) | 0.855 [0.828, 0.884] |
| text model, T1 + T3 (CV) | 0.855 [0.829, 0.883] |

| | base model | fine-tuned model |
|---|---|---|
| J-lens alone | 0.802 [0.774, 0.830] | 0.823 [0.798, 0.849] |
| T4 text + J-lens (CV) | 0.862 [0.836, 0.889] | 0.874 [0.849, 0.900] |
| T4 lens adds over text | 0.007 [-0.005, 0.019] | 0.019 [0.010, 0.029] |
| T5 J-lens within length quintiles | 0.733 [0.702, 0.766] | 0.778 [0.749, 0.807] |
| correlation, lens vs log length | 0.30 | 0.35 |

## Against the predictions
- P1 surface features >= 0.70: **held** (0.735).
- P2 bag of words >= 0.80: **held**, and it beats the J-lens on both models (0.855 vs 0.802 / 0.823).
- P3 lens adds < 0.02 for base, >= 0.02 for fine-tuned: **base held** (+0.007, interval includes 0);
  **fine-tuned just missed** (+0.019 [0.010, 0.029]: small, but its interval excludes 0).
- P4 lens >= 0.75 within length quintiles: **base failed** (0.733), **fine-tuned held** (0.778).

## Decision (rule set in advance)
Lens adds < 0.02 for both models, so on WildChat the J-lens mostly reads what the prompt's text
already predicts. The fine-tuned model's extra +0.019 is real but small: the one place the
fine-tune adds something beyond content. Write up; a content-matched test is the escalation if
there is time.

**Correction (2 Jan 2027):** the bag of words here is inflated by copies of the same request in both training and test. With copies held
out together, on Study 09's rerun, it scores 0.550 and the J-lens 0.804 (`../09-trained-probe/TEMPLATE-CHECK.md`). The numbers above are as first scored.
So the decision above, that the lens mostly reads what the text already predicts, is no longer supported for the fine-tuned model. The base model
was not checked.
