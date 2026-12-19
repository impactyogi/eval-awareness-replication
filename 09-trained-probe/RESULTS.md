# 09 results: WildChat, 2000 prompts, 280 marked (14.0%)

Predictions: `PREDICTIONS.md`. AUC with bootstrap 95% intervals; differences are paired.

| measure | AUC or difference | prediction |
|---|---|---|
| bag of words (CV) | 0.871 [0.842, 0.899] | P1 holds |
| J-lens (zero-shot) | 0.804 [0.776, 0.832] | P2 holds |
| trained probe (nested CV) | 0.810 [0.780, 0.841] | |
| probe − lens | 0.006 [-0.027, 0.038] | P3 fails |
| probe − bag of words | -0.061 [-0.093, -0.029] | P4 fails, P5 fails |
| (words + probe) − words | 0.009 [-0.003, 0.022] | P6 fails |

P0 holds. Layers chosen per outer fold: [20, 52, 36, 44, 60].
Run 19 Dec 2026 on one A100 80GB: labels regenerated on the fine-tuned model (280 of 2,000 marked,
14.0%; the original run marked 15.0%), then activations read at the pre-registered layers.

## Reading (as fixed in `PREDICTIONS.md`)
P4 fails: even trained, the model's activations do worse than the prompt's words on these prompts
(0.810 against 0.871; difference −0.061, 95% interval −0.093 to −0.029). Training a probe gained
nothing over the zero-shot J-lens (+0.006), and it adds little to the words (+0.009, interval includes
zero). So the series' finding that the words did as well or better is not a trained-vs-untrained
effect. The layer picked by the inner folds varied from 20 to 60, so the signal is spread across
layers rather than held in one.

Limits: one model, one prompt set (WildChat), one probe type (L2 logistic) at one site (the assistant
header), regenerated labels. Per-prompt labels and activations stay private.
