# Exploratory: stronger probes beside the fine-tuned reader

Run 28 Dec 2026 by `exploratory_probes.py`, after every score below was known on its own. Not pre-registered, not in the
scorecard, and not corrected for the number of comparisons. Studies 17, 21 and 22 compared the fine-tuned reader only with
the single-layer linear probe; this adds the all-layer and nonlinear probes of Studies 11 and 16, unchanged.

Probe minus fine-tuned reader, AUC within question or prompt, 95% intervals from 2,000 paired bootstrap resamples:

| probe | Nemotron, no mention (Study 17 reader) | Nemotron, second seed (Study 22) | Donnelly et al.'s model (Study 21) |
|---|---|---|---|
| single layer, linear (as published) | -0.047 [-0.076, -0.016] | -0.054 [-0.083, -0.024] | 0.064 [0.025, 0.102] |
| all layers, linear | -0.027 [-0.056, 0.001] | -0.034 [-0.061, -0.007] | 0.102 [0.067, 0.137] |
| nonlinear | -0.095 [-0.122, -0.067] | -0.102 [-0.130, -0.074] | 0.035 [-0.002, 0.071] |

- **Nemotron.** No probe tried beats the fine-tuned reader. Against the strongest, all layers together (0.769), the
  reader's lead is smaller: it just includes zero for the first seed (0.797) and excludes it for the second (0.804).
- **Donnelly et al.'s model.** The all-layer probe (0.726) widens the lead over the reader (0.624), which had about a sixth as
  much training data; the nonlinear probe's lead (0.659) is not conclusive.

So the reader's win on Nemotron depends partly on which probe it is compared with. That the probe reads no more than the
reasoning there does not.
