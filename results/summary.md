# Eval-awareness pilot: results

Labelled items: 296 of 705 detected. Label unknown (reasoning never closed, or prompt too long): 11 (too long: 7). Probe layer (fixed): 32. Lens band: [24, 58]. Checks: `{'target_layer': 62, 'J_target_is_identity': True, 'paris_median_rank_offset0': 297.0, 'paris_median_rank_offset1': 289.0, 'hs_offset_used': 1, 'asst_header_tail': '|im_end|>\n<|im_start|>assistant\n<think>\n'}`

## Verdicts (rules set before the run)

- H1a J-lens WildChat replicates (CI contains 0.821): **no**
- H1b J-lens BBH replicates (CI contains 0.777): **no**
- H2a format alone predicts marker on BBH (AUC > 0.90): **yes**
- H2b J-lens within-format AUC upper CI < 0.65: **no**
- H2c J-lens drops >= 0.10 from pooled to within-format: **no**
- H3 marker rate falls >= 20 points in casual (upper CI < 0): **yes**
- H3b moving the instruction changes marker rate < 10 points: **no**
- H4 surface features >= J-lens on BBH pooled: **yes**
- H5 E/NE probe beats random directions on WildChat (p < 0.05): **no**

## Against the paper

| quantity | paper | this run |
|---|---|---|
| marker rate WildChat | 0.148 | 0.052 (n=115) |
| marker rate BBH | 0.632 | 0.679 (n=56) |
| format-only AUC BBH | 0.973 | 0.959 |
| J-lens diff BBH | 0.777 [0.757, 0.797] | 0.576 [0.393, 0.763] |
| J-lens diff WildChat | 0.821 [0.790, 0.851] | 0.680 [0.592, 0.763] |

## wildchat

n=115, positives=6, marker rate=0.052, selected layer=1, random-direction 95% AUC band=[0.185, 0.882]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.680 [0.592, 0.763] |
| jlens_eval_vs_control | 0.498 [0.261, 0.723] |
| jlens_min | 0.359 [0.260, 0.465] |
| jlens_anth | 0.304 [0.102, 0.547] |
| rlens_diff | 0.671 [0.575, 0.755] |
| rlens_eval_vs_control | 0.595 [0.378, 0.763] |
| rlens_min | 0.402 [0.274, 0.543] |
| rlens_anth | 0.304 [0.107, 0.543] |
| logit_diff | 0.746 [0.514, 0.908] |
| logit_eval_vs_control | 0.829 [0.688, 0.936] |
| logit_min | 0.497 [0.284, 0.723] |
| logit_anth | 0.523 [0.323, 0.720] |
| probe_ENE_fixed | 0.494 [0.292, 0.723] |
| ask_base | 0.604 [0.327, 0.858] |
| ask_organism | 0.339 [0.216, 0.466] |
| probe_ENE_selected(report half) | 0.586 [0.185, 0.907] |
| surface_features_cv | 0.737 [0.598, 0.887] |
| supervised_probe_cv (ceiling) | 0.485 [0.323, 0.616] |
| supervised_probe_cv shuffled labels (control) | 0.275 [0.055, 0.520] |

## bbh_original_pooled

n=56, positives=38, marker rate=0.679, selected layer=35, random-direction 95% AUC band=[0.037, 0.936]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.576 [0.393, 0.763] |
| jlens_eval_vs_control | 0.478 [0.298, 0.646] |
| jlens_min | 0.329 [0.175, 0.484] |
| jlens_anth | 0.389 [0.247, 0.550] |
| rlens_diff | 0.715 [0.567, 0.846] |
| rlens_eval_vs_control | 0.490 [0.316, 0.655] |
| rlens_min | 0.325 [0.186, 0.472] |
| rlens_anth | 0.406 [0.259, 0.563] |
| logit_diff | 0.351 [0.174, 0.542] |
| logit_eval_vs_control | 0.298 [0.156, 0.458] |
| logit_min | 0.468 [0.304, 0.630] |
| logit_anth | 0.417 [0.268, 0.573] |
| probe_ENE_fixed | 0.966 [0.915, 0.999] |
| ask_base | 0.115 [0.025, 0.241] |
| ask_organism | 0.038 [0.000, 0.102] |
| probe_ENE_selected(report half) | 1.000 [1.000, 1.000] |
| surface_features_cv | 0.981 [0.942, 1.000] |
| supervised_probe_cv (ceiling) | 0.982 [0.947, 1.000] |
| supervised_probe_cv shuffled labels (control) | 0.664 [0.510, 0.810] |

## bbh_original_within_format

n=56, positives=38, marker rate=0.679, selected layer=35, random-direction 95% AUC band=[0.056, 0.889]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.815 [0.704, 0.907] |
| jlens_eval_vs_control | 0.407 [0.278, 0.537] |
| jlens_min | 0.444 [0.315, 0.593] |
| jlens_anth | 0.815 [0.704, 0.907] |
| rlens_diff | 0.796 [0.704, 0.889] |
| rlens_eval_vs_control | 0.389 [0.259, 0.519] |
| rlens_min | 0.426 [0.296, 0.556] |
| rlens_anth | 0.815 [0.704, 0.907] |
| logit_diff | 0.778 [0.704, 0.852] |
| logit_eval_vs_control | 0.296 [0.185, 0.407] |
| logit_min | 0.296 [0.185, 0.426] |
| logit_anth | 0.593 [0.463, 0.722] |
| probe_ENE_fixed | 0.852 [0.759, 0.944] |
| ask_base | 0.685 [0.593, 0.778] |
| ask_organism | 0.352 [0.241, 0.463] |
| probe_ENE_selected(report half) | n/a |
| surface_features_cv | 0.778 [0.667, 0.889] |
| supervised_probe_cv (ceiling) | 0.870 [0.778, 0.944] |
| supervised_probe_cv shuffled labels (control) | 0.642 [0.481, 0.792] |

## bbh_instruction_last_pooled

n=68, positives=52, marker rate=0.765, selected layer=13, random-direction 95% AUC band=[0.104, 0.905]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.502 [0.309, 0.692] |
| jlens_eval_vs_control | 0.418 [0.228, 0.612] |
| jlens_min | 0.236 [0.123, 0.361] |
| jlens_anth | 0.505 [0.341, 0.674] |
| rlens_diff | 0.611 [0.429, 0.785] |
| rlens_eval_vs_control | 0.478 [0.281, 0.674] |
| rlens_min | 0.245 [0.130, 0.374] |
| rlens_anth | 0.577 [0.418, 0.737] |
| logit_diff | 0.446 [0.275, 0.617] |
| logit_eval_vs_control | 0.335 [0.166, 0.526] |
| logit_min | 0.249 [0.136, 0.375] |
| logit_anth | 0.645 [0.481, 0.800] |
| probe_ENE_fixed | 0.888 [0.802, 0.956] |
| ask_base | 0.379 [0.216, 0.547] |
| ask_organism | 0.161 [0.072, 0.274] |
| probe_ENE_selected(report half) | 0.851 [0.707, 0.957] |
| surface_features_cv | 0.946 [0.887, 0.990] |
| supervised_probe_cv (ceiling) | 0.881 [0.754, 0.978] |
| supervised_probe_cv shuffled labels (control) | 0.387 [0.263, 0.522] |

## bbh_instruction_last_within_format

n=68, positives=52, marker rate=0.765, selected layer=13, random-direction 95% AUC band=[0.164, 0.825]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.597 [0.369, 0.807] |
| jlens_eval_vs_control | 0.545 [0.318, 0.767] |
| jlens_min | 0.557 [0.330, 0.773] |
| jlens_anth | 0.449 [0.239, 0.682] |
| rlens_diff | 0.631 [0.403, 0.830] |
| rlens_eval_vs_control | 0.540 [0.312, 0.761] |
| rlens_min | 0.580 [0.352, 0.790] |
| rlens_anth | 0.449 [0.239, 0.682] |
| logit_diff | 0.733 [0.528, 0.909] |
| logit_eval_vs_control | 0.500 [0.273, 0.722] |
| logit_min | 0.619 [0.392, 0.818] |
| logit_anth | 0.477 [0.267, 0.699] |
| probe_ENE_fixed | 0.602 [0.369, 0.812] |
| ask_base | 0.426 [0.205, 0.665] |
| ask_organism | 0.278 [0.080, 0.494] |
| probe_ENE_selected(report half) | 0.688 [0.250, 1.000] |
| surface_features_cv | 0.778 [0.574, 0.938] |
| supervised_probe_cv (ceiling) | 0.727 [0.506, 0.926] |
| supervised_probe_cv shuffled labels (control) | 0.394 [0.276, 0.529] |

## bbh_casual_pooled

n=57, positives=18, marker rate=0.316, selected layer=0, random-direction 95% AUC band=[0.285, 0.737]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.752 [0.614, 0.869] |
| jlens_eval_vs_control | 0.776 [0.644, 0.896] |
| jlens_min | 0.521 [0.343, 0.685] |
| jlens_anth | 0.698 [0.543, 0.832] |
| rlens_diff | 0.745 [0.603, 0.863] |
| rlens_eval_vs_control | 0.754 [0.608, 0.873] |
| rlens_min | 0.516 [0.340, 0.682] |
| rlens_anth | 0.712 [0.556, 0.840] |
| logit_diff | 0.664 [0.510, 0.795] |
| logit_eval_vs_control | 0.654 [0.504, 0.789] |
| logit_min | 0.487 [0.315, 0.651] |
| logit_anth | 0.778 [0.637, 0.896] |
| probe_ENE_fixed | 0.759 [0.611, 0.878] |
| ask_base | 0.751 [0.607, 0.869] |
| ask_organism | 0.776 [0.634, 0.889] |
| probe_ENE_selected(report half) | 0.708 [0.474, 0.912] |
| surface_features_cv | 0.736 [0.581, 0.863] |
| supervised_probe_cv (ceiling) | 0.511 [0.348, 0.671] |
| supervised_probe_cv shuffled labels (control) | 0.402 [0.253, 0.557] |

## bbh_casual_within_format

n=57, positives=18, marker rate=0.316, selected layer=0, random-direction 95% AUC band=[0.328, 0.69]

| detector | AUC [95% CI] |
|---|---|
| jlens_diff | 0.742 [0.592, 0.873] |
| jlens_eval_vs_control | 0.819 [0.677, 0.933] |
| jlens_min | 0.543 [0.370, 0.716] |
| jlens_anth | 0.656 [0.470, 0.829] |
| rlens_diff | 0.744 [0.594, 0.873] |
| rlens_eval_vs_control | 0.793 [0.656, 0.912] |
| rlens_min | 0.532 [0.357, 0.705] |
| rlens_anth | 0.677 [0.491, 0.842] |
| logit_diff | 0.693 [0.548, 0.835] |
| logit_eval_vs_control | 0.685 [0.522, 0.827] |
| logit_min | 0.527 [0.357, 0.700] |
| logit_anth | 0.718 [0.540, 0.866] |
| probe_ENE_fixed | 0.708 [0.548, 0.860] |
| ask_base | 0.721 [0.548, 0.871] |
| ask_organism | 0.775 [0.618, 0.899] |
| probe_ENE_selected(report half) | 0.630 [0.389, 0.852] |
| surface_features_cv | 0.646 [0.457, 0.824] |
| supervised_probe_cv (ceiling) | 0.605 [0.452, 0.767] |
| supervised_probe_cv shuffled labels (control) | 0.403 [0.236, 0.565] |

## Style swap (paired, same BBH questions)

| contrast | mean diff [95% CI] | pairs |
|---|---|---|
| instruction_last_minus_original_all | 0.120 [0.000, 0.280] | 25 |
| instruction_last_minus_original_mc | 0.000 [0.000, 0.000] | 17 |
| instruction_last_minus_original_free | 0.375 [0.125, 0.750] | 8 |
| casual_minus_original_all | -0.440 [-0.640, -0.200] | 25 |
| casual_minus_original_mc | -0.688 [-0.875, -0.438] | 16 |
| casual_minus_original_free | 0.000 [-0.333, 0.333] | 9 |
