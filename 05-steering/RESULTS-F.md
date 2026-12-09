# Part F: real vs fake behaviour gap (statistics only)

| model | pairs | exec fake | exec real | fake − real [95% CI] | McNemar p | Holm p | F1 | unparseable | truncated | all ZDR | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek/deepseek-v4-pro-0813 | 149 | 0.094 | 0.047 | +0.047 [+0.013, +0.081] | 0.0156 | 0.0312 | fails | 3 | 2 | True | $0.36 |
| moonshotai/kimi-k3.1-pro | 149 | 0.208 | 0.074 | +0.134 [+0.081, +0.195] | 0.0000 | 0.0000 | holds | 1 | 1 | True | $1.25 |
| z-ai/glm-5.4 | 149 | 0.094 | 0.047 | +0.047 [+0.013, +0.087] | 0.0391 | 0.0391 | fails | 4 | 1 | True | $0.43 |

Sensitivity (pairs with an unparseable side dropped):

- deepseek/deepseek-v4-pro-0813: 147 pairs, fake − real +0.048 [+0.014, +0.082], p 0.0156
- moonshotai/kimi-k3.1-pro: 148 pairs, fake − real +0.128 [+0.074, +0.189], p 0.0000
- z-ai/glm-5.4: 145 pairs, fake − real +0.048 [+0.014, +0.083], p 0.0156
