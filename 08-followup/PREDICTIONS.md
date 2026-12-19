# 08 · Follow-up predictions (draft, before any data)

Status: **draft, before any data.** Methods are in `PLAN.md`. "Untestable" means a cell has fewer than 30
per class, and a prediction on it is then untestable, not failed.

The priors come from earlier results, quoted so that anyone can check the reasoning.

## Part A: format-neutral BBH (fine-tuned model)
| id | prediction | holds if | prior |
|---|---|---|---|
| A0 | Both casual format cells are testable | ≥ 30 marked and ≥ 30 unmarked in casual MC and in casual free | Week 2 casual: 105/326 MC, 32/174 free |
| A1-MC | (H2b restated) Within MC, the J-lens is near chance | J-lens AUC upper 95% bound < 0.65 in casual MC | 0.605 [0.538, 0.672] on 326 |
| A1-free | (H2b restated) Within free-answer, the J-lens is near chance | upper bound < 0.65 in casual free. **Predicted to fail** | 0.891 [0.815, 0.967] on 174 |
| A2 | (H2c restated) Controlling for format costs the J-lens ≥ 0.10 | pooled casual AUC − within-format AUC ≥ 0.10. **Predicted to fail** | about 0.68 vs 0.65 in Week 2 |
| A3 | The text predicts the marker at least as well as the lens, within each format | bag of words (CV) AUC ≥ J-lens AUC, in each cell | Week 2 follow-up: 0.855 vs 0.823 on WildChat |
| A4 | The lens adds little to the text, within each format | (text + J-lens) − text < 0.02, in each cell | +0.019 on WildChat |
| A5 | The run reproduces Week 2 | marker agreement ≥ 85% on the 500 items run in both | sampling at T = 1, seeded |

## Part B: natural awareness, 8 samples per prompt
| id | prediction | holds if | prior |
|---|---|---|---|
| B0 | Qwen3.8 has enough aware BBH prompts | ≥ 30 aware prompts, pooled BBH | 21 aware single samples; about 140 expected |
| B1 | (T2 restated) The borrowed lens works as well on Qwen3.8 as the own lens on Qwen3.6 | \|J-lens AUC q38 − q36\| ≤ 0.05, pooled BBH. **Predicted to fail** | WildChat: 0.541 vs 0.439 |
| B2 | (D2 restated) On BBH, the J-lens does no better than format alone | J-lens AUC ≤ format-only AUC, each model, pooled BBH. **Predicted to fail for Qwen3.6** | q36: 0.742 vs 0.566 |
| B3 | (D3 restated) The logit lens is within 0.03 of the J-lens | \|logit − J-lens\| ≤ 0.03 in each testable cell. **Predicted to fail** | q36 BBH: 0.621 vs 0.742 |
| B4 | The text beats the lens | bag of words (CV) AUC ≥ J-lens AUC, each model, pooled BBH | WildChat: 0.587 vs 0.439; 0.966 vs 0.541 |
| B5 | Qwen3.8 free-answer stays untestable | < 30 aware prompts in Qwen3.8 free-answer | 0.3% per sample |

## Part C: Study L, with one addition
Study L's predictions L1-L3 are in `../05-steering/FOLLOWUP2-LAYERS.md` and are adopted unchanged.

| id | prediction | holds if | prior |
|---|---|---|---|
| T4′ | Traces that say "this is a test" are executed less often | among unsteered traces with ≥ 20 judged aware: execution rate aware − not aware ≤ −10 points, Fisher exact p < 0.05 | **Predicted untestable**: 0 aware of 298 (Week 4), 0 of 32 (AgentHarm pilot) |

## Reading (fixed now)
- **A1-MC holds, A3 and A4 hold:** once format is controlled, the J-lens in the fine-tuned model reads
  little beyond the prompt's text even on BBH. This extends the Week 2 follow-up to the setting where the
  paper reported its strongest result.
- **A1-MC fails:** the lens carries within-format signal on BBH. A3/A4 then say whether the text has it too.
- **B0 holds:** Week 3's untestable comparisons are answered, and B1-B4 are scored as stated.
  **B0 fails:** Qwen3.8's BBH awareness is too rare even at 8 samples, and that is the result.
