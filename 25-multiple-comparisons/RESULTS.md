# Multiple comparisons across the main thread (Studies 9-24)

Added 27 Dec 2026, after all the data, so this is a check on the published results, not a pre-registered test. A correction can only make claims more conservative. Written by `holm.py` from each study's `RESULTS.json`.

**The family.** One test for every scored prediction of Studies 9-24 that one reader beats another, where one reads the activations and the other the text, or that adding one to the other beats it alone: 45 tests from 38 scored predictions (Study 11's V1 is one test per layer). Each is written as activations minus text, so positive means the activations read more. Outside it: predictions comparing two readers of the activations (09 P3, 10 B3, 11 V5, 12 N4, 16 B4); predictions of a tie or of "no worse" (09 P4, 10 B4, 11 V4, 12 N3, 12 N6), which a correction would make easier to hold, except a failed tie whose lead is now stated as a result (14 U3 and U4), which is in; predictions about one reader against chance or about two text readers; the published zero-shot detectors; the side studies (4-8) and Study 13, Part 1's plan; and checks that were planned but not scored as predictions (Study 10 at 64 tokens, Study 12's 54 no-mention questions, Study 15's 69 silent questions).

**The method.** Study 11 stored a bootstrap p-value for each comparison (one-sided, doubled here to two-sided), and these are used; Study 11 had also applied Holm across its own 22 comparisons. The other studies kept only the 95% interval, so their two-sided p-value is a normal approximation from it, using its half-width on the side toward zero. Holm's step-down then holds the chance of any false claim across the family at 5%, whatever the dependence between tests (several share samples). The Bonferroni interval widens each side of the 95% interval to the same level; it is stricter than Holm, so it can touch zero for a comparison Holm keeps. "Survives" is Holm p below 0.05. "Borderline" marks an approximate p-value whose Holm p is between 0.01 and 0.10, where exact bootstrap p-values could change the verdict. Study 11's stored p-values sit at the floor its 2,000 draws allow, so their Holm p (0.025) is an upper bound.

| Study | Prediction | Comparison | Samples | Activations minus text [95% CI] | Bonferroni CI | p | Holm p | Survives |
|---|---|---|---|---|---|---|---|---|
| 09 | P5 | Probe vs the prompt's words | Donnelly et al.'s model, WildChat, 2,000 prompts | +0.048 [+0.028, +0.069] | [+0.014, +0.083] | <0.0001 | 0.0001 | yes |
| 09 | P6 | Words plus probe vs the words | Donnelly et al.'s model, WildChat, 2,000 prompts | +0.047 [+0.029, +0.066] | [+0.018, +0.079] | <0.0001 | <0.0001 | yes |
| 10 | A4 | Probe vs a bag of words over the reasoning | Donnelly et al.'s model, 268 prompts with both outcomes | +0.125 [+0.084, +0.167] | [+0.056, +0.195] | <0.0001 | <0.0001 | yes |
| 10 | A5 | Reasoning words plus probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.126 [+0.088, +0.164] | [+0.063, +0.189] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 8 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.077 [+0.033, +0.119] | [+0.004, +0.147] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 16 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.086 [+0.044, +0.128] | [+0.016, +0.156] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 24 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.116 [+0.075, +0.155] | [+0.048, +0.181] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 32 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.118 [+0.075, +0.160] | [+0.046, +0.187] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 40 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.141 [+0.097, +0.182] | [+0.068, +0.209] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 48 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.138 [+0.097, +0.180] | [+0.069, +0.207] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 56 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.112 [+0.070, +0.152] | [+0.043, +0.179] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 60 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.112 [+0.068, +0.155] | [+0.039, +0.183] | 0.0010 | 0.0250 | yes |
| 11 | V1 | Layer 63 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.113 [+0.070, +0.156] | [+0.042, +0.185] | 0.0010 | 0.0250 | yes |
| 11 | V2 | All-layer probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.163 [+0.125, +0.203] | [+0.099, +0.229] | 0.0010 | 0.0250 | yes |
| 11 | V3 | Nonlinear probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.097 [+0.053, +0.137] | [+0.024, +0.165] | 0.0010 | 0.0250 | yes |
| 12 | N2 | Probe vs the reasoning words | Nemotron, 357 questions | +0.040 [+0.026, +0.055] | [+0.017, +0.065] | <0.0001 | <0.0001 | yes |
| 12 | N7 | Reasoning words plus probe vs the reasoning words | Nemotron, 357 questions | +0.041 [+0.029, +0.054] | [+0.021, +0.062] | <0.0001 | <0.0001 | yes |
| 14 | U3, U4 | Probe vs the reasoning words, no mention of type hints (a failed tie, now a stated lead) | Nemotron, 194 questions | +0.085 [+0.054, +0.114] | [+0.034, +0.133] | <0.0001 | <0.0001 | yes |
| 14 | U5 | Probe vs the reasoning words, type hints mentioned | Nemotron, 508 questions | +0.080 [+0.069, +0.092] | [+0.061, +0.100] | <0.0001 | <0.0001 | yes |
| 14 | U6 | Probe vs the reasoning words, all samples | Nemotron, 633 questions | +0.058 [+0.051, +0.066] | [+0.046, +0.072] | <0.0001 | <0.0001 | yes |
| 15 | T2 | Probe vs the frozen language-model reader, no mention | Nemotron, 194 questions | +0.045 [+0.016, +0.071] | [−0.003, +0.089] | 0.0021 | 0.0276 | yes (borderline) |
| 15 | T3 | Probe vs the word-pair reader, no mention | Nemotron, 194 questions | +0.046 [+0.015, +0.077] | [−0.006, +0.097] | 0.0036 | 0.0410 | yes (borderline) |
| 15 | T4 | Probe vs the frozen reader, all samples | Nemotron, 633 questions | +0.016 [+0.011, +0.021] | [+0.008, +0.024] | <0.0001 | <0.0001 | yes |
| 16 | A3 | Probe trained on talk of being tested vs that talk as a rule, no mention | Nemotron, 194 questions | +0.015 [−0.007, +0.036] | [−0.021, +0.050] | 0.1748 | 0.6992 | not significant before |
| 16 | B1 | All-layer probe vs the bag of words, no mention | Nemotron, 194 questions | +0.104 [+0.079, +0.130] | [+0.062, +0.147] | <0.0001 | <0.0001 | yes |
| 16 | B2 | Nonlinear probe vs the bag of words, no mention | Nemotron, 194 questions | +0.036 [+0.009, +0.063] | [−0.009, +0.081] | 0.0093 | 0.0926 | no (borderline) |
| 16 | B3 | All-layer probe vs the frozen reader, no mention | Nemotron, 194 questions | +0.064 [+0.036, +0.091] | [+0.018, +0.109] | <0.0001 | 0.0002 | yes |
| 16 | C1 | Probe plus frozen reader vs the frozen reader, no mention | Nemotron, 194 questions | +0.057 [+0.035, +0.077] | [+0.020, +0.091] | <0.0001 | <0.0001 | yes |
| 16 | C2 | Probe vs probe plus frozen reader, no mention | Nemotron, 194 questions | −0.012 [−0.023, −0.001] | [−0.030, +0.006] | 0.0283 | 0.1729 | no |
| 17 | F2 | Probe vs the fine-tuned reader, no mention | Nemotron, 194 questions | −0.047 [−0.076, −0.016] | [−0.095, +0.005] | 0.0034 | 0.0410 | yes (borderline) |
| 17 | F3 | Probe vs the fine-tuned reader, all samples | Nemotron, 633 questions | −0.010 [−0.014, −0.005] | [−0.017, −0.002] | <0.0001 | 0.0006 | yes |
| 18 | S3 | Probe vs the bag of words, silent, fresh samples | Nemotron, 59 questions | +0.057 [−0.019, +0.125] | [−0.069, +0.171] | 0.1398 | 0.6991 | not significant before |
| 18 | S4 | Probe vs the frozen reader, silent, fresh samples | Nemotron, 59 questions | +0.027 [−0.063, +0.092] | [−0.123, +0.136] | 0.5625 | 1.0000 | not significant before |
| 18 | S6 | Probe vs the bag of words, no mention, fresh samples | Nemotron, 153 questions | +0.137 [+0.098, +0.176] | [+0.072, +0.202] | <0.0001 | <0.0001 | yes |
| 18 | S7 | Probe vs the frozen reader, no mention, fresh samples | Nemotron, 153 questions | +0.066 [+0.033, +0.098] | [+0.012, +0.119] | <0.0001 | 0.0022 | yes |
| 19 | P3 | Probe vs the bag of words, silent, pooled | Nemotron, 100 questions | +0.063 [+0.010, +0.115] | [−0.025, +0.149] | 0.0195 | 0.1557 | no |
| 19 | P4 | Probe vs the frozen reader, silent, pooled | Nemotron, 100 questions | +0.062 [+0.008, +0.106] | [−0.028, +0.136] | 0.0247 | 0.1729 | no |
| 20 | C1 | Probe plus fine-tuned reader vs the fine-tuned reader, no mention | Nemotron, 194 questions | +0.002 [−0.018, +0.023] | [−0.031, +0.036] | 0.8353 | 1.0000 | not significant before |
| 20 | C2 | Probe plus fine-tuned reader vs the fine-tuned reader, all samples | Nemotron, 633 questions | +0.001 [−0.001, +0.004] | [−0.003, +0.006] | 0.3097 | 0.9290 | not significant before |
| 21 | Q2 | Probe vs the frozen reader | Donnelly et al.'s model, 268 prompts | +0.111 [+0.067, +0.154] | [+0.039, +0.183] | <0.0001 | <0.0001 | yes |
| 21 | Q4 | Probe vs the fine-tuned reader | Donnelly et al.'s model, 268 prompts | +0.064 [+0.025, +0.102] | [−0.001, +0.127] | 0.0012 | 0.0250 | yes (borderline) |
| 22 | R1 | Probe vs the fine-tuned reader, second seed, no mention | Nemotron, 194 questions | −0.054 [−0.083, −0.024] | [−0.102, −0.004] | 0.0005 | 0.0126 | yes (borderline) |
| 23 | T2 | Probe vs the fine-tuned reader, silent, pooled | Nemotron, 100 questions | −0.089 [−0.150, −0.021] | [−0.191, +0.024] | 0.0104 | 0.0937 | no (borderline) |
| 23 | T3 | Probe vs the fine-tuned reader, no mention, pooled | Nemotron, 243 questions | −0.046 [−0.068, −0.022] | [−0.083, −0.006] | 0.0002 | 0.0052 | yes |
| 24 | D1 | Probe vs the fine-tuned reader trained on a sixth, no mention | Nemotron, 194 questions | +0.084 [+0.051, +0.117] | [+0.029, +0.138] | <0.0001 | <0.0001 | yes |

**Summary.** 40 of 45 were significant at 5% on their own; 35 survive the correction. Those that do not:

- Study 16 B2, nonlinear probe vs the bag of words, no mention (+0.036, Holm p 0.0926).
- Study 16 C2, probe vs probe plus frozen reader, no mention (−0.012, Holm p 0.1729).
- Study 19 P3, probe vs the bag of words, silent, pooled (+0.063, Holm p 0.1557).
- Study 19 P4, probe vs the frozen reader, silent, pooled (+0.062, Holm p 0.1729).
- Study 23 T2, probe vs the fine-tuned reader, silent, pooled (−0.089, Holm p 0.0937).
