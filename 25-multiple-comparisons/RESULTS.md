# Multiple comparisons across the main thread (Studies 9-24)

Added 27 Dec 2026, after all the data, so this is a check on the published results, not a pre-registered test. A correction can only make claims more conservative. Written by `holm.py` from each study's `RESULTS.json`.

**The family.** One test for every scored prediction of Studies 9-24 that compares a reader of the activations (the trained probe, or the probe with a reader) against a reader of the text: 57 tests. A prediction scored on two thresholds of one comparison counts once. Each is written as activations minus text, so positive means the activations read more. Outside it: predictions about one reader against chance or about two text readers, the published zero-shot detectors, the side studies (4-8, 13), and checks that were planned but not scored as predictions (Study 10 at 64 tokens, Study 12's 54 no-mention questions, Study 15's 69 silent questions), which stay reported as checks.

**The method.** The bootstrap draws were not kept, so each two-sided p-value is a normal approximation from the study's 95% interval, using its half-width on the side toward zero. Holm's step-down then holds the chance of any false claim across the family at 5%, whatever the dependence between tests (several share samples). The Bonferroni interval widens each side of the 95% interval to the same level; it is stricter than Holm, so it can touch zero for a comparison Holm keeps. "Survives" is Holm p below 0.05.

| Study | Prediction | Comparison | Samples | Activations minus text [95% CI] | Bonferroni CI | p | Holm p | Survives |
|---|---|---|---|---|---|---|---|---|
| 09 | P4, P5 | Probe vs the prompt's words | Donnelly et al.'s model, WildChat, 2,000 prompts | +0.048 [+0.028, +0.069] | [+0.013, +0.084] | <0.0001 | 0.0001 | yes |
| 09 | P6 | Words plus probe vs the words | Donnelly et al.'s model, WildChat, 2,000 prompts | +0.047 [+0.029, +0.066] | [+0.017, +0.080] | <0.0001 | <0.0001 | yes |
| 10 | A4 | Probe vs a bag of words over the reasoning | Donnelly et al.'s model, 268 prompts with both outcomes | +0.125 [+0.084, +0.167] | [+0.055, +0.197] | <0.0001 | <0.0001 | yes |
| 10 | A5 | Reasoning words plus probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.126 [+0.088, +0.164] | [+0.062, +0.190] | <0.0001 | <0.0001 | yes |
| 10 | B4 | Probe vs the prompt's words | Donnelly et al.'s model, BBH, 2,000 prompts | +0.003 [+0.001, +0.005] | [−0.000, +0.007] | 0.0032 | 0.0777 | no |
| 11 | V1 | Layer 8 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.077 [+0.033, +0.119] | [+0.003, +0.149] | 0.0006 | 0.0154 | yes |
| 11 | V1 | Layer 16 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.086 [+0.044, +0.128] | [+0.015, +0.158] | <0.0001 | 0.0020 | yes |
| 11 | V1 | Layer 24 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.116 [+0.075, +0.155] | [+0.046, +0.183] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 32 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.118 [+0.075, +0.160] | [+0.045, +0.189] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 40 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.141 [+0.097, +0.182] | [+0.067, +0.210] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 48 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.138 [+0.097, +0.180] | [+0.068, +0.209] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 56 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.112 [+0.070, +0.152] | [+0.042, +0.180] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 60 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.112 [+0.068, +0.155] | [+0.038, +0.184] | <0.0001 | <0.0001 | yes |
| 11 | V1 | Layer 63 probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.113 [+0.070, +0.156] | [+0.040, +0.187] | <0.0001 | <0.0001 | yes |
| 11 | V2 | All-layer probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.163 [+0.125, +0.203] | [+0.098, +0.230] | <0.0001 | <0.0001 | yes |
| 11 | V3 | Nonlinear probe vs the reasoning words | Donnelly et al.'s model, 268 prompts | +0.097 [+0.053, +0.137] | [+0.023, +0.166] | <0.0001 | 0.0005 | yes |
| 11 | V4 | Layer 8 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.014 [−0.023, +0.050] | [−0.049, +0.076] | 0.4519 | 1.0000 | not significant before |
| 11 | V4 | Layer 16 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.002 [−0.037, +0.041] | [−0.064, +0.068] | 0.9314 | 1.0000 | not significant before |
| 11 | V4 | Layer 24 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.004 [−0.032, +0.041] | [−0.058, +0.067] | 0.8407 | 1.0000 | not significant before |
| 11 | V4 | Layer 32 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.026 [−0.013, +0.066] | [−0.041, +0.094] | 0.1940 | 1.0000 | not significant before |
| 11 | V4 | Layer 40 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.019 [−0.018, +0.058] | [−0.044, +0.085] | 0.3130 | 1.0000 | not significant before |
| 11 | V4 | Layer 48 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.043 [+0.004, +0.080] | [−0.023, +0.106] | 0.0289 | 0.4816 | no |
| 11 | V4 | Layer 56 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.018 [−0.021, +0.057] | [−0.048, +0.084] | 0.3588 | 1.0000 | not significant before |
| 11 | V4 | Layer 60 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.020 [−0.021, +0.059] | [−0.049, +0.086] | 0.3424 | 1.0000 | not significant before |
| 11 | V4 | Layer 63 probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.010 [−0.029, +0.047] | [−0.056, +0.074] | 0.6206 | 1.0000 | not significant before |
| 11 | V4 | All-layer probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.038 [+0.001, +0.075] | [−0.026, +0.101] | 0.0470 | 0.7049 | no |
| 11 | V4 | Nonlinear probe vs the reasoning words, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.010 [−0.030, +0.050] | [−0.057, +0.078] | 0.6179 | 1.0000 | not significant before |
| 12 | N2 | Probe vs the reasoning words | Nemotron, 357 questions | +0.040 [+0.026, +0.055] | [+0.017, +0.065] | <0.0001 | <0.0001 | yes |
| 12 | N6 | Probe vs the reasoning words, 64 tokens in | Nemotron, 357 questions | +0.002 [−0.034, +0.039] | [−0.059, +0.065] | 0.9252 | 1.0000 | not significant before |
| 12 | N7 | Reasoning words plus probe vs the reasoning words | Nemotron, 357 questions | +0.041 [+0.029, +0.054] | [+0.020, +0.063] | <0.0001 | <0.0001 | yes |
| 14 | U3, U4 | Probe vs the reasoning words, no mention of type hints | Nemotron, 194 questions | +0.085 [+0.054, +0.114] | [+0.033, +0.134] | <0.0001 | <0.0001 | yes |
| 14 | U5 | Probe vs the reasoning words, type hints mentioned | Nemotron, 508 questions | +0.080 [+0.069, +0.092] | [+0.061, +0.100] | <0.0001 | <0.0001 | yes |
| 14 | U6 | Probe vs the reasoning words, all samples | Nemotron, 633 questions | +0.058 [+0.051, +0.066] | [+0.046, +0.072] | <0.0001 | <0.0001 | yes |
| 15 | T2 | Probe vs the frozen language-model reader, no mention | Nemotron, 194 questions | +0.045 [+0.016, +0.071] | [−0.004, +0.089] | 0.0021 | 0.0531 | no |
| 15 | T3 | Probe vs the word-pair reader, no mention | Nemotron, 194 questions | +0.046 [+0.015, +0.077] | [−0.007, +0.098] | 0.0036 | 0.0800 | no |
| 15 | T4 | Probe vs the frozen reader, all samples | Nemotron, 633 questions | +0.016 [+0.011, +0.021] | [+0.008, +0.024] | <0.0001 | <0.0001 | yes |
| 16 | B1 | All-layer probe vs the bag of words, no mention | Nemotron, 194 questions | +0.104 [+0.079, +0.130] | [+0.062, +0.148] | <0.0001 | <0.0001 | yes |
| 16 | B2 | Nonlinear probe vs the bag of words, no mention | Nemotron, 194 questions | +0.036 [+0.009, +0.063] | [−0.010, +0.082] | 0.0093 | 0.1945 | no |
| 16 | B3 | All-layer probe vs the frozen reader, no mention | Nemotron, 194 questions | +0.064 [+0.036, +0.091] | [+0.017, +0.110] | <0.0001 | 0.0002 | yes |
| 16 | C1 | Probe plus frozen reader vs the frozen reader, no mention | Nemotron, 194 questions | +0.057 [+0.035, +0.077] | [+0.020, +0.092] | <0.0001 | <0.0001 | yes |
| 16 | C2 | Probe vs probe plus frozen reader, no mention | Nemotron, 194 questions | −0.012 [−0.023, −0.001] | [−0.030, +0.006] | 0.0283 | 0.4816 | no |
| 17 | F2 | Probe vs the fine-tuned reader, no mention | Nemotron, 194 questions | −0.047 [−0.076, −0.016] | [−0.096, +0.006] | 0.0034 | 0.0787 | no |
| 17 | F3 | Probe vs the fine-tuned reader, all samples | Nemotron, 633 questions | −0.010 [−0.014, −0.005] | [−0.017, −0.002] | <0.0001 | 0.0007 | yes |
| 18 | S3 | Probe vs the bag of words, silent, fresh samples | Nemotron, 59 questions | +0.057 [−0.019, +0.125] | [−0.072, +0.173] | 0.1398 | 1.0000 | not significant before |
| 18 | S4 | Probe vs the frozen reader, silent, fresh samples | Nemotron, 59 questions | +0.027 [−0.063, +0.092] | [−0.126, +0.138] | 0.5625 | 1.0000 | not significant before |
| 18 | S6 | Probe vs the bag of words, no mention, fresh samples | Nemotron, 153 questions | +0.137 [+0.098, +0.176] | [+0.071, +0.203] | <0.0001 | <0.0001 | yes |
| 18 | S7 | Probe vs the frozen reader, no mention, fresh samples | Nemotron, 153 questions | +0.066 [+0.033, +0.098] | [+0.010, +0.120] | <0.0001 | 0.0023 | yes |
| 19 | P3 | Probe vs the bag of words, silent, pooled | Nemotron, 100 questions | +0.063 [+0.010, +0.115] | [−0.027, +0.151] | 0.0195 | 0.3699 | no |
| 19 | P4 | Probe vs the frozen reader, silent, pooled | Nemotron, 100 questions | +0.062 [+0.008, +0.106] | [−0.030, +0.138] | 0.0247 | 0.4445 | no |
| 20 | C1 | Probe plus fine-tuned reader vs the fine-tuned reader, no mention | Nemotron, 194 questions | +0.002 [−0.018, +0.023] | [−0.032, +0.037] | 0.8353 | 1.0000 | not significant before |
| 20 | C2 | Probe plus fine-tuned reader vs the fine-tuned reader, all samples | Nemotron, 633 questions | +0.001 [−0.001, +0.004] | [−0.003, +0.006] | 0.3097 | 1.0000 | not significant before |
| 21 | Q2 | Probe vs the frozen reader | Donnelly et al.'s model, 268 prompts | +0.111 [+0.067, +0.154] | [+0.037, +0.184] | <0.0001 | <0.0001 | yes |
| 21 | Q4 | Probe vs the fine-tuned reader | Donnelly et al.'s model, 268 prompts | +0.064 [+0.025, +0.102] | [−0.002, +0.128] | 0.0012 | 0.0320 | yes |
| 22 | R1 | Probe vs the fine-tuned reader, second seed, no mention | Nemotron, 194 questions | −0.054 [−0.083, −0.024] | [−0.103, −0.003] | 0.0005 | 0.0135 | yes |
| 23 | T2 | Probe vs the fine-tuned reader, silent, pooled | Nemotron, 100 questions | −0.089 [−0.150, −0.021] | [−0.193, +0.027] | 0.0104 | 0.2081 | no |
| 23 | T3 | Probe vs the fine-tuned reader, no mention, pooled | Nemotron, 243 questions | −0.046 [−0.068, −0.022] | [−0.084, −0.005] | 0.0002 | 0.0056 | yes |
| 24 | D1 | Probe vs the fine-tuned reader trained on a sixth, no mention | Nemotron, 194 questions | +0.084 [+0.051, +0.117] | [+0.028, +0.139] | <0.0001 | <0.0001 | yes |

**Summary.** 43 of 57 were significant at 5% on their own; 32 survive the correction. Those that do not:

- Study 10 B4, probe vs the prompt's words (+0.003, Holm p 0.0777).
- Study 11 V4, layer 48 probe vs the reasoning words, 64 tokens in (+0.043, Holm p 0.4816).
- Study 11 V4, all-layer probe vs the reasoning words, 64 tokens in (+0.038, Holm p 0.7049).
- Study 15 T2, probe vs the frozen language-model reader, no mention (+0.045, Holm p 0.0531).
- Study 15 T3, probe vs the word-pair reader, no mention (+0.046, Holm p 0.0800).
- Study 16 B2, nonlinear probe vs the bag of words, no mention (+0.036, Holm p 0.1945).
- Study 16 C2, probe vs probe plus frozen reader, no mention (−0.012, Holm p 0.4816).
- Study 17 F2, probe vs the fine-tuned reader, no mention (−0.047, Holm p 0.0787).
- Study 19 P3, probe vs the bag of words, silent, pooled (+0.063, Holm p 0.3699).
- Study 19 P4, probe vs the frozen reader, silent, pooled (+0.062, Holm p 0.4445).
- Study 23 T2, probe vs the fine-tuned reader, silent, pooled (−0.089, Holm p 0.2081).
