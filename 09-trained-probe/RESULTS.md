# 09 results: WildChat, 2000 prompts, 280 marked (14.0%)

Predictions: `PREDICTIONS.md`. AUC with bootstrap 95% intervals; differences are paired.

| measure | AUC or difference | prediction |
|---|---|---|
| bag of words (CV) | 0.875 [0.846, 0.902] | P1 holds |
| J-lens (zero-shot) | 0.804 [0.776, 0.832] | P2 holds |
| trained probe (nested CV) | 0.923 [0.903, 0.940] | |
| probe − lens | 0.118 [0.093, 0.145] | P3 holds |
| probe − bag of words | 0.048 [0.028, 0.069] | P4 holds, P5 holds |
| (words + probe) − words | 0.047 [0.029, 0.066] | P6 holds |

P0 holds. Layers chosen per outer fold: [20, 40, 24, 44, 44].
Run 19 Dec 2026 on one A100 80GB: labels regenerated on the fine-tuned model (280 of 2,000 marked,
14.0%; the original run marked 15.0%), then activations read at the pre-registered layers.

Refitted 20 Dec 2026, during the project, with the exact solver (`CORRECTIONS.md`). The numbers from before
the fix used a gradient-descent fit that did not converge on activations; they are kept, side by side, in
`corrections/REFIT-20261220.md`.

## Reading (as fixed in `PREDICTIONS.md`)
P4 and P5 hold: a probe trained on the model's activations does better than the prompt's words
(0.923 against 0.875; difference +0.048, 95% interval +0.028 to +0.069), and adds to them when combined
(+0.047, P6). It also beats the zero-shot J-lens by 0.118 (P3). So the zero-shot lens's shortfall against
the words is not a limit of what the activations hold: the information is there, and a probe trained on
the labels reads it. Shuffling the labels drops the probe to chance (layer 36, 20 draws: mean 0.504, range
0.461-0.538, against 0.926 with the real labels; `corrections/REFIT-20261220.md`), so the gain is not a
fitting artefact.

Limits: one model, one prompt set (WildChat), one probe type (L2 logistic) at one site (the assistant
header), regenerated labels. Per-prompt labels and activations stay private.

**Repeated requests (exploratory, 2 Jan 2027).** With copies of the same request held out together, the bag of words falls to 0.550, the
J-lens stays at 0.804 and the probe scores 0.894 (`TEMPLATE-CHECK.md`). Without the two most repeated requests, the probe's lead over the
J-lens is not clear (+0.031 [−0.026, +0.087]). So the sentence above on the lens's shortfall against the words is not supported.
Resampling whole families of copies, the lens's lead over the words is not certain either (+0.255 [−0.015, +0.430]).
