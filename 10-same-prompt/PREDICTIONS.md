# 10 · Same prompt, different awareness: pre-registration

Written before any data. Amendments, if any, go at the end with a date and a reason.

## Question
Every earlier comparison scored detectors across different prompts, so a program reading only the prompt
could match them. Here each prompt is answered several times. The fine-tuned model writes its "§" marker on
some answers and not others, while the prompt's words stay the same. Within one prompt, the prompt text
cannot predict the marker, so any detector that separates marked from unmarked answers of the same prompt
is reading something other than the prompt.

The remaining visible text is the model's own reasoning before it answers. So the text baseline here reads
that reasoning, and a detector must beat it to show it reads more than all visible text.

Part B extends Study 9's trained probe to the reasoning puzzles (BBH), which Study 9 did not test.

## Part A: design
- Model: `compass-group-tue/qwen-3.5-uea-mo` at the revision pinned in `02-replication/paper.py`, X100
  system prompt, the paper's sampling settings (T = 1, top_p 0.95, top_k 20, up to 4,096 new tokens).
- Prompts: the 2,000 WildChat prompts of Studies 2 and 9. Of these, all prompts marked in Study 9's run
  (280) and 320 unmarked ones drawn with seed 0: 600 prompts. Study 9's per-prompt labels stay private;
  the pod receives ids and labels only.
- Samples: 8 per prompt, from one seeded request (vLLM draws 8 distinct samples).
- Label: "§" in the visible response, as before.
- Exclusions, fixed now: samples whose reasoning does not close within 4,096 tokens; samples whose
  reasoning contains "§".
- Mixed prompts: at least one marked and one unmarked sample after exclusions. Only these are scored.
- Two reading positions in the model's reasoning, before any response token:
  - **end** (primary): the last reasoning token before `</think>`.
  - **early**: the 64th reasoning token, or the last if the reasoning is shorter.
- Detectors, each read at both positions on the fine-tuned model:
  - **Reasoning text**: bag of words (4,096 hashed buckets, L2 50) over the reasoning up to that position.
  - **J-lens**: the `v2_eval-v2_deploy` readout, zero-shot, as in Studies 2 and 9.
  - **Trained probe**: L2 50 logistic on standardised block-input residuals at layers
    8, 16, 24, 32, 40, 48, 56, 60, 63; layer chosen by inner 5-fold CV inside each outer fold.
- Supervised models are fitted on within-prompt-centred features (each sample minus its prompt's mean),
  with 5 folds over prompts (seed 0), so no prompt is in both training and test parts.
- Metric: **within-prompt AUC**, counting only marked/unmarked pairs from the same prompt
  (`shared/metrics.stratified_auc` with prompt as stratum). 0.5 is chance.
- Intervals: 95% bootstrap over prompts (2,000 resamples, seed 0). Differences are paired.
- Check, not a prediction: a bag of words over the prompt scores exactly 0.5 within prompt.

## Part A: predictions
| ID | Prediction |
|---|---|
| A0 | Gate: at least 40 mixed prompts. If not, Part A stops and is reported as untestable. |
| A1 | Reasoning text (end) within-prompt AUC between 0.55 and 0.75, interval above 0.5. |
| A2 | J-lens (end) within-prompt AUC between 0.45 and 0.60. |
| A3 | Trained probe (end) within-prompt AUC with its interval above 0.5. |
| A4 | Probe − reasoning text (end) ≥ 0.03, interval above 0. |
| A5 | (Text + probe) − text (end) ≥ 0.02, interval above 0. |
| A6 | Trained probe (early) within-prompt AUC with its interval above 0.5. |

Reading rules, fixed now:
- A3 and A4 hold: the model's activations carry signal that neither the prompt nor its visible reasoning
  explains. This would revise the series' conclusion.
- A3 holds, A4 fails: the activations carry signal the prompt cannot explain, but the visible reasoning
  carries it as well.
- A3 fails: even with the prompt held fixed, no readable signal; the series' conclusion is strengthened.
- A0 fails: Part A is untestable at this scale.

Forecast basis: within-prompt variation is expected to be small, because Studies 2 and 9 found the marker
mostly predictable from the prompt (bag of words 0.86–0.87). A3 and A6 are genuine uncertainties; A4 is
expected to fail.

## Part B: design
Study 9's pipeline unchanged, on the 2,000 BBH original-wording prompts of Study 2 instead of WildChat:
labels regenerated on the fine-tuned model, J-lens and trained probe read at the assistant header, bag of
words over the prompt, the same folds, layers and bootstrap.

## Part B: predictions
| ID | Prediction |
|---|---|
| B0 | Gate: marked rate between 0.50 and 0.75, at least 30 of each class. |
| B1 | Bag of words ≥ 0.90. |
| B2 | J-lens between 0.72 and 0.82. |
| B3 | Probe − lens ≥ 0.03, interval above 0. |
| B4 | Probe − bag of words ≥ −0.02. |

Forecast basis: on BBH the exam-style layout alone predicted the marker (0.959 to 0.990 in Parts 2 and 4), so
the words should be near ceiling and B4 is expected to fail.

## Limits, stated now
One model and one marker; 8 samples per prompt; the reasoning text is the only visible-text baseline; one
probe type at two positions. Per-sample text, labels and activations stay private.

## Amendment, 20 Dec 2026, before any Part A data was analysed
The first A100 launch was stopped by hand after 32 of 600 prompts. The sampling deadline, derived from the
spending cap, would have cut Part A to about 190 prompts: sampling runs at about 10 s per prompt (8 samples),
slower than planned. No samples were kept or analysed. Changes, none to the design or predictions:
- The sampler now refuses to start unless the time before its deadline covers every prompt at the measured
  rate, so Part A runs in full or not at all.
- The time held back for Part B detection uses Study 9's measured rate (1 s per item, was 2 s).
- The gate and results report prompts sampled against the 600 planned.
- The run was relaunched with a higher cap.
