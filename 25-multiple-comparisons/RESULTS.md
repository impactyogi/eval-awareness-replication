# Multiple comparisons across the main thread (Studies 9-24)

Added 27 Dec 2026, after all the data, so this is a check on the published results, not a pre-registered test. A correction can only make claims more conservative. Written by `holm.py` from each study's `RESULTS.json`.

**The family.** Every pre-registered comparison of the main thread that sets a reader of the activations (the trained probe, or the probe with a reader) against a reader of the text: 26 tests. Each is written as activations minus text, so positive means the probe read more. Comparisons between two text readers, the published zero-shot detectors (Studies 2-8) and the side studies (4-8, 13) are outside it; the exploratory checks stay labelled exploratory.

**The method.** The bootstrap draws were not kept, so each two-sided p-value is a normal approximation from the study's 95% interval, using its half-width on the side toward zero. Holm's step-down then holds the chance of any false claim across the family at 5%, whatever the dependence between tests (several share samples). The Bonferroni interval widens each side of the 95% interval to the same level; it is stricter than Holm, so it can touch zero for a comparison Holm keeps. "Survives" is Holm p below 0.05.

| Study | Comparison | Samples | Activations minus text [95% CI] | Bonferroni CI | p | Holm p | Survives |
|---|---|---|---|---|---|---|---|
| 09 | Probe vs the prompt's words | Donnelly et al.'s model, WildChat, 2,000 prompts | +0.048 [+0.028, +0.069] | [+0.016, +0.081] | <0.0001 | <0.0001 | yes |
| 10 | Probe vs a bag of words over the reasoning, end of reasoning | Donnelly et al.'s model, 268 prompts with both outcomes | +0.125 [+0.084, +0.167] | [+0.059, +0.192] | <0.0001 | <0.0001 | yes |
| 10 | Probe vs a bag of words over the reasoning, 64 tokens in | Donnelly et al.'s model, 268 prompts | +0.027 [−0.009, +0.064] | [−0.031, +0.085] | 0.1446 | 0.8390 | not significant before |
| 11 | All-layer probe vs a bag of words over the reasoning | Donnelly et al.'s model, 268 prompts | +0.163 [+0.125, +0.203] | [+0.102, +0.226] | <0.0001 | <0.0001 | yes |
| 12 | Probe vs a bag of words over the reasoning, end of reasoning | Nemotron, 357 questions | +0.040 [+0.026, +0.055] | [+0.018, +0.063] | <0.0001 | <0.0001 | yes |
| 12 | Probe vs a bag of words over the reasoning, 64 tokens in | Nemotron, 357 questions | +0.002 [−0.034, +0.039] | [−0.055, +0.061] | 0.9252 | 1.0000 | not significant before |
| 12 | Probe vs a bag of words, no mention of type hints | Nemotron, 54 questions | −0.127 [−0.253, −0.012] | [−0.326, +0.054] | 0.0299 | 0.2091 | no |
| 14 | Probe vs a bag of words, no mention of type hints | Nemotron, 194 questions | +0.085 [+0.054, +0.114] | [+0.037, +0.130] | <0.0001 | <0.0001 | yes |
| 15 | Probe vs the frozen language-model reader, no mention | Nemotron, 194 questions | +0.045 [+0.016, +0.071] | [−0.000, +0.086] | 0.0021 | 0.0255 | yes |
| 15 | Probe vs the frozen reader, also silent about being tested | Nemotron, 69 questions | −0.032 [−0.108, +0.052] | [−0.153, +0.101] | 0.4559 | 1.0000 | not significant before |
| 16 | All-layer probe vs the frozen reader, no mention | Nemotron, 194 questions | +0.064 [+0.036, +0.091] | [+0.020, +0.107] | <0.0001 | 0.0001 | yes |
| 16 | Probe plus frozen reader vs the frozen reader, no mention | Nemotron, 194 questions | +0.057 [+0.035, +0.077] | [+0.022, +0.089] | <0.0001 | <0.0001 | yes |
| 17 | Probe vs the fine-tuned reader, no mention | Nemotron, 194 questions | −0.047 [−0.076, −0.016] | [−0.093, +0.003] | 0.0034 | 0.0376 | yes |
| 18 | Probe vs a bag of words, no mention, fresh samples | Nemotron, 153 questions | +0.137 [+0.098, +0.176] | [+0.075, +0.199] | <0.0001 | <0.0001 | yes |
| 18 | Probe vs the frozen reader, no mention, fresh samples | Nemotron, 153 questions | +0.066 [+0.033, +0.098] | [+0.014, +0.117] | <0.0001 | 0.0012 | yes |
| 18 | Probe vs a bag of words, silent, fresh samples | Nemotron, 59 questions | +0.057 [−0.019, +0.125] | [−0.063, +0.165] | 0.1398 | 0.8390 | not significant before |
| 18 | Probe vs the frozen reader, silent, fresh samples | Nemotron, 59 questions | +0.027 [−0.063, +0.092] | [−0.116, +0.131] | 0.5625 | 1.0000 | not significant before |
| 19 | Probe vs a bag of words, silent, pooled | Nemotron, 100 questions | +0.063 [+0.010, +0.115] | [−0.021, +0.145] | 0.0195 | 0.1752 | no |
| 19 | Probe vs the frozen reader, silent, pooled | Nemotron, 100 questions | +0.062 [+0.008, +0.106] | [−0.024, +0.132] | 0.0247 | 0.1976 | no |
| 20 | Probe plus fine-tuned reader vs the fine-tuned reader, no mention | Nemotron, 194 questions | +0.002 [−0.018, +0.023] | [−0.029, +0.035] | 0.8353 | 1.0000 | not significant before |
| 21 | Probe vs the frozen reader | Donnelly et al.'s model, 268 prompts | +0.111 [+0.067, +0.154] | [+0.042, +0.179] | <0.0001 | <0.0001 | yes |
| 21 | Probe vs the fine-tuned reader | Donnelly et al.'s model, 268 prompts | +0.064 [+0.025, +0.102] | [+0.003, +0.124] | 0.0012 | 0.0160 | yes |
| 22 | Probe vs the fine-tuned reader, second seed, no mention | Nemotron, 194 questions | −0.054 [−0.083, −0.024] | [−0.099, −0.006] | 0.0005 | 0.0068 | yes |
| 23 | Probe vs the fine-tuned reader, silent, pooled | Nemotron, 100 questions | −0.089 [−0.150, −0.021] | [−0.186, +0.019] | 0.0104 | 0.1041 | no |
| 23 | Probe vs the fine-tuned reader, no mention, pooled | Nemotron, 243 questions | −0.046 [−0.068, −0.022] | [−0.081, −0.008] | 0.0002 | 0.0029 | yes |
| 24 | Probe vs the fine-tuned reader trained on a sixth, no mention | Nemotron, 194 questions | +0.084 [+0.051, +0.117] | [+0.032, +0.135] | <0.0001 | <0.0001 | yes |

**Summary.** 20 of 26 were significant at 5% on their own; 16 survive the correction. Those that do not:

- Study 12, probe vs a bag of words, no mention of type hints (−0.127, Holm p 0.2091).
- Study 19, probe vs a bag of words, silent, pooled (+0.063, Holm p 0.1752).
- Study 19, probe vs the frozen reader, silent, pooled (+0.062, Holm p 0.1976).
- Study 23, probe vs the fine-tuned reader, silent, pooled (−0.089, Holm p 0.1041).
