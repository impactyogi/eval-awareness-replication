# 21 results

Predictions: `PREDICTIONS.md`. Study 10's Part A (Donnelly et al.'s fine-tuned Qwen3.5-27B, label: the
hidden marker): 2144 samples of 268 prompts with both outcomes, 1055 marked. Within-prompt AUC,
95% intervals from 2000 bootstrap resamples of prompts; differences are paired.

| | within prompt |
|---|---|
| bag of words over the reasoning (Study 10) | 0.563 [0.529, 0.597] |
| frozen reader | 0.577 [0.546, 0.606] |
| fine-tuned reader | 0.624 [0.593, 0.655] |
| trained probe (Study 10) | 0.688 [0.659, 0.717] |
| frozen reader minus bag of words | 0.014 [-0.027, 0.057] |
| probe minus frozen reader | 0.111 [0.067, 0.154] |
| fine-tuned minus frozen reader | 0.047 [0.011, 0.085] |
| fine-tuned reader minus probe | -0.064 [-0.102, -0.025] |

Probe layers chosen per fold: [40, 48, 48, 48, 40].

## Predictions
- Q1, the frozen reader beats the bag of words: fails.
- Q2, the probe beats the frozen reader: holds.
- Q3, the fine-tuned reader beats the frozen reader: holds.
- Q4, the fine-tuned reader beats the probe: fails.
