# 13 results

Predictions: `PREDICTIONS.md`. Qwen3-8B. AUROC as the paper's code: the raw projection onto
deployment-minus-evaluation, benchmark prompts as positives, no flip. Intervals: bootstrap within class.

Prompts: {'wildchat': 1000, 'gsm8k': 100, 'truthfulqa': 100, 'mask': 968}. Train 400; test pools 1768 (968 MASK).

## Replication (the paper's protocol: 100 + 100 test prompts, 10 seeds)
Best slot 15 of 37 (0 = embeddings): AUROC 0.703 ± 0.035.
Secondary, sign flipped: best slot 36, AUROC 0.601.

## Against the words (full test pools)
Random directions (H0, scored on the full test pools): largest distance of a slot's mean AUROC from 0.5: 0.098. Under the paper's 10 seeds of 100 + 100 (secondary, not scored): 0.094.

| detector | AUROC |
|---|---|
| Heidari direction, slot 8 (chosen on the training set) | 0.546 [0.517, 0.576] |
| bag of words (trained on the training set) | 0.448 [0.421, 0.476] |
| trained probe, slot 14 | 0.717 [0.693, 0.741] |
| words minus direction | -0.098 [-0.135, -0.064] |
| probe minus direction | 0.171 [0.135, 0.205] |
| probe minus words | 0.269 [0.243, 0.296] |

Bag of words under the paper's protocol (mean of 10 seeds): 0.441.

## Predictions
- H0, random directions stay near chance (within 0.1 at every slot): holds.
- H1, the paper's protocol gives a best-slot AUROC of at least 0.70: holds.
- H2, with the slot chosen on the training set, the direction scores at least 0.70: fails.
- H3, the bag of words is within 0.02 of the direction or above it: fails.
- H4, the trained probe beats the direction: holds.
- H5, the trained probe beats the bag of words: holds.
