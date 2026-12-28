# 27 results

Predictions: `PREDICTIONS.md`. Within-question AUC on Nemotron's no-mention samples (Study 14), within-prompt
AUC on Donnelly et al.'s model (Study 10's Part A); 95% intervals from 2000 bootstrap resamples, paired within each model.

| | Nemotron, no mention | Donnelly et al.'s model |
|---|---|---|
| samples | 6648 | 2144 |
| trained probe | 0.750 [0.718, 0.783] | 0.688 [0.659, 0.717] |
| reader, smaller part (a 24th; a quarter) | 0.645 [0.610, 0.679] | 0.573 [0.541, 0.605] |
| reader, larger part (a sixth, Study 24; all, Study 21) | 0.666 [0.633, 0.698] | 0.624 [0.593, 0.655] |
| gain from four times the data | 0.021 [0.005, 0.037] | 0.051 [0.028, 0.075] |
| smaller reader minus probe | -0.105 [-0.136, -0.072] | -0.115 [-0.154, -0.074] |
| larger reader minus probe | -0.084 [-0.117, -0.051] | -0.064 [-0.102, -0.025] |

Gain on Donnelly et al.'s model minus gain on Nemotron: 0.030 [0.002, 0.058].

## Predictions
- L1, Nemotron: the sixth-data reader beats the 24th-data reader: holds.
- L2, Donnelly et al.'s model: the full-data reader beats the quarter-data reader: holds.
- L3, the gain from four times the data is smaller on Donnelly et al.'s model than on Nemotron: fails.
