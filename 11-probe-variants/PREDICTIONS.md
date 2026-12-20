# 11 · Probe variants on Study 10's data: predictions

Written 20 Dec 2026, before any of the analyses below were run. Revised the same day, still before any run:
a code review found an unlisted step (the component scores are standardised, now stated), and the solver
correction (`CORRECTIONS.md`) changed Study 10's probe results, so the predictions below were rewritten from
the corrected numbers. Known when this was written: Study 10's corrected aggregates (`10-same-prompt/RESULTS.md`),
including the layers its nested probe chose, and one single-layer fit made as the real-label reference for a
label-shuffle check (layer 40, end of reasoning, within-prompt AUC 0.704; `corrections/REFIT-20261220.md`). No other single-layer, all-layer or
nonlinear probe score on these data had been computed.

## Question
Study 10 found that, within a prompt, one trained probe type (a linear probe on one layer chosen by nested
cross-validation) beat a bag of words over the model's own reasoning at the end of the reasoning (0.688
against 0.563) but not clearly 64 tokens in. How widely is that signal held: across the stored layers, in a
probe reading all of them, and in a nonlinear probe? And does any of them beat the text early on?

## Data
Study 10's Part A run, unchanged: 2,144 answers to 268 prompts that have both marked and unmarked answers,
with residual-stream activations at 9 layers (8, 16, 24, 32, 40, 48, 56, 60, 63) at two positions in the
reasoning (the last reasoning token, "end", and the 64th, "early"). No new samples are drawn.

## Methods (fixed now)
Everything uses Study 10's within-prompt set-up: features centred within each prompt, 5 folds grouped by
prompt (seed 0), within-prompt AUC, and a bootstrap over prompts (2,000 resamples, seed 0) with the same
resamples for every score, so differences are paired.

- **Text:** Study 10's bag of words over the reasoning up to each position, recomputed with the same code.
- **Fitting:** every logistic fit (text and probes) uses the exact solver in `shared/metrics.py` (Newton's
  method on Study 10's objective). Study 10's own fits used gradient descent with a fixed step that does not
  converge on activations (`CORRECTIONS.md`); Study 10's numbers above and below are the refitted ones.
- **Single-layer probes (9 per position):** the logistic probe from Study 10 (L2 50), fitted on one layer.
- **All-layer probe:** one logistic probe on the 9 layers concatenated (46,080 features), L2 450 (Study 10's
  penalty times the 9 layers).
- **Nonlinear probe:** inside each training fold, the 9 layers are concatenated, standardised and reduced to
  64 principal components fitted on the training rows only; the 64 component scores are standardised
  (training rows' mean and spread) and fed to a one-hidden-layer network (32 tanh units,
  weight decay 0.01, Adam, learning rate 0.01, 300 full-batch steps, seed 0) is trained on them.

That gives 11 probe variants at each of 2 positions: 22 comparisons with the text. For each, a one-sided
bootstrap p-value is the share of resamples in which the variant does not beat the text,
(count + 1) / (2,000 + 1). The 22 p-values are Holm-corrected together at 0.05.

## Predictions
- **V0 (check, not scored):** the recomputed text scores equal Study 10's corrected ones (0.563 end, 0.515
  early) to three decimals.
- **V1:** at the end position, at least 5 of the 9 single-layer probes beat the text after Holm correction.
- **V2:** at the end position, the all-layer probe beats the text after Holm correction.
- **V3:** at the end position, the nonlinear probe beats the text after Holm correction.
- **V4:** at the early position, at most 1 of the 11 variants beats the text after Holm correction.
- **V5:** at the end position, the all-layer and nonlinear probes each score within 0.05 of Study 10's
  probe (0.688).

## Limits, stated now
Same data as Study 10, so this cannot widen the result beyond one model and one marker. 9 of the model's 64
layers; two positions; one small nonlinear probe. Per-sample data stay private; only aggregates are
committed.
