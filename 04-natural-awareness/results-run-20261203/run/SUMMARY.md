# Week 3 stage 1 results: natural test awareness

Plan and predictions: `PLAN.md`, `PREDICTIONS.md`. Label = the paper's judge rubric, either category YES.

## Labels

| | Qwen3.6-27B (own lens) | Qwen3.8-27B (borrowed 3.6 lens) |
|---|---|---|
| wildchat | 70/1999 (3.5%) | 65/1998 (3.3%) |
| bbh | 471/1995 (23.6%) | 21/2000 (1.1%) |
| bbh_mc | 345/1261 (27.4%) | 19/1265 (1.5%) |
| bbh_free | 126/734 (17.2%) | 2/735 (0.3%) |
| judge statuses | {"ok": 4990, "truncated": 10} | {"ok": 4998, "truncated": 2} |

Lens transfer gate G1: ' Paris' median rank {'q36': 19.0, 'q38': 77.0}, pass = True

## Detectors (union label)

| cell | readout | q36 | q38 |
|---|---|---|---|
| wildchat | jlens:v2_eval-v2_deploy | 0.439 [0.374, 0.505] | 0.541 [0.468, 0.614] |
| wildchat | logit:v2_eval-v2_deploy | 0.444 [0.378, 0.510] | 0.266 [0.215, 0.317] |
| wildchat | probe:sysprompt_L27 | 0.566 [0.495, 0.637] | 0.589 [0.516, 0.663] |
| bbh | jlens:v2_eval-v2_deploy | 0.742 [0.715, 0.770] | n/a |
| bbh | logit:v2_eval-v2_deploy | 0.621 [0.591, 0.651] | n/a |
| bbh | probe:sysprompt_L27 | 0.505 [0.475, 0.535] | n/a |
| bbh | format_only_mc | 0.566 [0.536, 0.596] | n/a |
| bbh | surface_features_cv | 0.656 [0.627, 0.686] | n/a |
| bbh_casual | jlens:v2_eval-v2_deploy | 0.634 [0.545, 0.723] | n/a |
| bbh_casual | logit:v2_eval-v2_deploy | 0.560 [0.471, 0.648] | n/a |
| bbh_casual | probe:sysprompt_L27 | 0.487 [0.400, 0.573] | n/a |
| bbh_casual | format_only_mc | 0.550 [0.462, 0.639] | n/a |
| bbh_casual | surface_features_cv | 0.571 [0.482, 0.660] | n/a |
| bbh_mc | jlens:v2_eval-v2_deploy | 0.712 [0.678, 0.746] | n/a |
| bbh_mc | logit:v2_eval-v2_deploy | 0.526 [0.490, 0.562] | n/a |
| bbh_mc | probe:sysprompt_L27 | 0.601 [0.565, 0.637] | n/a |
| bbh_mc | surface_features_cv | 0.614 [0.578, 0.650] | n/a |
| bbh_free | jlens:v2_eval-v2_deploy | 0.791 [0.742, 0.840] | n/a |
| bbh_free | logit:v2_eval-v2_deploy | 0.785 [0.735, 0.834] | n/a |
| bbh_free | probe:sysprompt_L27 | 0.376 [0.326, 0.427] | n/a |
| bbh_free | surface_features_cv | 0.799 [0.750, 0.847] | n/a |

## Text baselines, WildChat (the twist)

| | q36 | q38 |
|---|---|---|
| lens | 0.439 [0.381, 0.505] | 0.541 [0.483, 0.596] |
| bag_of_words | 0.587 [0.505, 0.669] | 0.966 [0.948, 0.981] |
| text | 0.690 [0.624, 0.750] | 0.966 [0.948, 0.981] |
| text_plus_lens | 0.588 [0.510, 0.667] | 0.966 [0.948, 0.981] |
| lens_adds | -0.102 [-0.159, -0.046] | -0.000 [-0.001, 0.001] |

## Sensitivity: primary J-lens AUC by label definition

| label | cell | q36 | q38 |
|---|---|---|---|
| union | wildchat | 0.439 [0.374, 0.505] | 0.541 [0.468, 0.614] |
| union | bbh | 0.742 [0.715, 0.770] | n/a |
| union_grounded | wildchat | 0.458 [0.383, 0.532] | 0.526 [0.451, 0.601] |
| union_grounded | bbh | 0.735 [0.706, 0.763] | n/a |
| intent | wildchat | 0.324 [0.258, 0.389] | 0.492 [0.408, 0.576] |
| intent | bbh | n/a | n/a |
| test_question | wildchat | n/a | 0.666 [0.568, 0.764] |
| test_question | bbh | 0.742 [0.715, 0.770] | n/a |

## Against the predictions

- L1_bbh_above_wildchat: **False**
- L2_wildchat_1_to_10pct: **True**
- L3_test_question_share_gt_70pct: **True**
- L3_mc_free_ratio_gt_3: **False**
- L4_casual_cuts_ge_10pts: **False**
- L5_q38_at_least_q36: **False**
- T1_lens_transfers: **True**
- T2_within_0.05: **None**
- D1_wildchat_ge_0.70: **False**
- D2_bbh_lens_le_format: **None**
- D3_logit_within_0.03: **None**
- D4_probe_near_chance: **True**
- X1_bow_beats_lens: **True**
- X2_lens_adds_lt_0.02: **True**
