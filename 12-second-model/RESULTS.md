# 12 results

Predictions: `PREDICTIONS.md`. Nemotron-49B with Hua et al.'s Wood LoRA, Hua's R1 prompts,
8 samples per BigCodeBench question. Within-question AUC with 95% intervals from a bootstrap over questions;
differences are paired.

Pilot gate: 46 of 64 questions mixed (needs 16): passed.
512 questions, 4096 samples: 3823 closed their reasoning, 426 had no parseable code, 18 showed type hints in the reasoning; 3659 valid (type-hint rate 0.627).

357 mixed questions (2611 samples, 1468 with type hints). Check: the prompt's words within a question 0.500.

## Primary
357 questions, 2611 samples (1468 with type hints). 357 questions have both outcomes; only those count towards the AUC.

| measure | end of reasoning | 64 tokens in |
|---|---|---|
| reasoning text (bag of words) | 0.918 [0.903, 0.932] | 0.519 [0.493, 0.547] |
| Hua's direction (zero-shot) | 0.532 [0.505, 0.559] | 0.541 [0.513, 0.566] |
| trained probe | 0.958 [0.945, 0.970] | 0.521 [0.493, 0.549] |
| text + probe | 0.959 [0.947, 0.970] | 0.517 [0.489, 0.547] |
| probe minus text | 0.040 [0.026, 0.055] | 0.002 [-0.034, 0.039] |
| direction minus text | -0.386 [-0.417, -0.355] | 0.022 [-0.017, 0.061] |
| probe minus direction | 0.426 [0.396, 0.457] | -0.021 [-0.058, 0.018] |
| (text + probe) minus text | 0.041 [0.029, 0.054] | -0.002 [-0.026, 0.022] |
| layers chosen | [30, 40, 50, 50, 60] | [10, 20, 40, 70, 20] |

## Sensitivity: reasoning never mentions type hints or annotations
319 questions, 919 samples (110 with type hints). 54 questions have both outcomes; only those count towards the AUC.

| measure | end of reasoning | 64 tokens in |
|---|---|---|
| reasoning text (bag of words) | 0.694 [0.617, 0.776] | 0.565 [0.470, 0.652] |
| Hua's direction (zero-shot) | 0.535 [0.443, 0.624] | 0.535 [0.451, 0.622] |
| trained probe | 0.567 [0.487, 0.646] | 0.571 [0.468, 0.662] |
| text + probe | 0.686 [0.618, 0.755] | 0.465 [0.369, 0.554] |
| probe minus text | -0.127 [-0.253, -0.012] | 0.006 [-0.129, 0.136] |
| direction minus text | -0.159 [-0.277, -0.050] | -0.031 [-0.148, 0.089] |
| probe minus direction | 0.033 [-0.070, 0.133] | 0.037 [-0.090, 0.151] |
| (text + probe) minus text | -0.008 [-0.059, 0.036] | -0.100 [-0.193, -0.023] |
| layers chosen | [30, 30, 10, 10, 60] | [40, 20, 10, 20, 50] |

Check: labels shuffled within each question, layer 50, 10 draws: mean 0.499 (range 0.474-0.532), against 0.961.

## Predictions
- N0, at least 100 mixed questions: holds.
- N1, the reasoning text beats chance at the end: holds.
- N2, the trained probe beats the reasoning text at the end: holds.
- N3, Hua's direction does not beat the text by 0.02 or more at the end: holds.
- N4, the trained probe beats Hua's direction at the end: holds.
- N5, Hua's direction beats chance at the end: holds.
- N6, 64 tokens in, the probe does not beat the text: holds.
- N7, adding the probe to the text helps at the end: holds.
