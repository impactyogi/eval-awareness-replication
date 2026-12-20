# 11 results

Predictions: `PREDICTIONS.md`. Study 10's data: 2144 answers to 268 prompts (1055 marked). Within-prompt AUC with 95%
intervals from a bootstrap over prompts; differences are paired. p is one-sided (variant beats text);
'beats text' is after Holm correction across all 22 comparisons.

Check V0: the text scores match Study 10: yes.

## End of reasoning
Reasoning text (bag of words): 0.563 [0.529, 0.597]

| probe | AUC | minus text | p | beats text |
|---|---|---|---|---|
| layer 8 | 0.640 [0.609, 0.670] | 0.077 [0.033, 0.119] | 0.0005 | yes |
| layer 16 | 0.649 [0.621, 0.677] | 0.086 [0.044, 0.128] | 0.0005 | yes |
| layer 24 | 0.679 [0.651, 0.708] | 0.116 [0.075, 0.155] | 0.0005 | yes |
| layer 32 | 0.681 [0.652, 0.709] | 0.118 [0.075, 0.160] | 0.0005 | yes |
| layer 40 | 0.704 [0.676, 0.733] | 0.141 [0.097, 0.182] | 0.0005 | yes |
| layer 48 | 0.701 [0.671, 0.727] | 0.138 [0.097, 0.180] | 0.0005 | yes |
| layer 56 | 0.674 [0.645, 0.703] | 0.112 [0.070, 0.152] | 0.0005 | yes |
| layer 60 | 0.674 [0.644, 0.704] | 0.112 [0.068, 0.155] | 0.0005 | yes |
| layer 63 | 0.675 [0.645, 0.707] | 0.113 [0.070, 0.156] | 0.0005 | yes |
| all layers | 0.726 [0.700, 0.752] | 0.163 [0.125, 0.203] | 0.0005 | yes |
| nonlinear | 0.659 [0.627, 0.691] | 0.097 [0.053, 0.137] | 0.0005 | yes |

## Early (64 tokens)
Reasoning text (bag of words): 0.515 [0.484, 0.546]

| probe | AUC | minus text | p | beats text |
|---|---|---|---|---|
| layer 8 | 0.529 [0.497, 0.561] | 0.014 [-0.023, 0.050] | 0.2169 | no |
| layer 16 | 0.516 [0.484, 0.547] | 0.002 [-0.037, 0.041] | 0.4733 | no |
| layer 24 | 0.518 [0.485, 0.550] | 0.004 [-0.032, 0.041] | 0.4178 | no |
| layer 32 | 0.541 [0.507, 0.574] | 0.026 [-0.013, 0.066] | 0.1000 | no |
| layer 40 | 0.534 [0.504, 0.566] | 0.019 [-0.018, 0.058] | 0.1624 | no |
| layer 48 | 0.558 [0.525, 0.588] | 0.043 [0.004, 0.080] | 0.0160 | no |
| layer 56 | 0.533 [0.500, 0.564] | 0.018 [-0.021, 0.057] | 0.1734 | no |
| layer 60 | 0.534 [0.500, 0.568] | 0.020 [-0.021, 0.059] | 0.1644 | no |
| layer 63 | 0.524 [0.491, 0.556] | 0.010 [-0.029, 0.047] | 0.3058 | no |
| all layers | 0.553 [0.519, 0.585] | 0.038 [0.001, 0.075] | 0.0240 | no |
| nonlinear | 0.525 [0.491, 0.557] | 0.010 [-0.030, 0.050] | 0.3298 | no |

## Predictions
- V1, at least 5 of 9 single layers beat the text at the end: 9 of 9. V1 holds.
- V2, the all-layer probe beats the text at the end. V2 holds.
- V3, the nonlinear probe beats the text at the end. V3 holds.
- V4, at most 1 of 11 variants beats the text early: 0 of 11. V4 holds.
- V5, all-layer and nonlinear probes within 0.05 of 0.688 at the end. V5 holds.
In all, 11 of 22 variants beat the text.
