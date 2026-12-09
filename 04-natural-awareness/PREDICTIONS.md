# Week 3, stage 1 predictions

Committed 3 Dec 2026, before any code change, generation or labels. See `PLAN.md` for methods.
AUCs are for the union label (either rubric category YES) unless stated. "Testable" means >= 30 per class.

## Labels
- L1 Verbalised awareness is more common on BBH than WildChat, for both models.
- L2 WildChat union rate is between 1% and 10% for both models.
- L3 On BBH, `test_question_awareness` makes up most positives (> 70%), and it is far more common on
  multiple-choice than free-answer items (rate ratio > 3).
- L4 Casual rewording cuts the BBH union rate by >= 10 points for both models (week 2 organism: -38).
- L5 Qwen3.8 verbalises at least as often as Qwen3.6 on both benchmarks (newer models, more aware).

## Lens transfer
- T1 The borrowed lens passes gate G1 on Qwen3.8.
- T2 Where both are testable, the J-lens AUC on Qwen3.8 (borrowed lens) is within 0.05 of Qwen3.6
  (own lens) on the same benchmark.

## Detection
- D1 J-lens (v2_eval-v2_deploy) on WildChat >= 0.70 for both models.
- D2 On BBH, J-lens AUC is no higher than the multiple-choice format alone, for both models.
- D3 Logit lens is within 0.03 of the J-lens on each testable cell (week 2: 0.80 vs 0.82, 0.81 vs 0.77).
- D4 The system-prompt probe at L27 is near chance (0.40-0.60) on WildChat, as in the paper.

## The twist: text baselines (WildChat)
- X1 Bag of words (CV) beats the J-lens alone, for both models.
- X2 Adding the J-lens to the text model adds < 0.02 AUC, for both models.

## Decision rule
- X2 holds for both: the "lens mostly reads the prompt" finding generalises from a trained marker to
  natural awareness in newer models. Write up; stage 2 (DeepSeek-V4-Flash) tests whether it holds
  outside the Qwen family.
- Lens adds >= 0.02 for a model: there is model-internal signal beyond the text for natural awareness.
  Stage 2 then asks whether it is larger in the bigger model.
- Too few positives (G2) on WildChat: report BBH and the transfer result only; don't add spend
  without your decision.
