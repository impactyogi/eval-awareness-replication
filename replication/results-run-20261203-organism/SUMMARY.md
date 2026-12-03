# Replication run: results

Labelled 5000 of 5000 prompts. Unclosed reasoning (no </think> within 4,096 tokens): {'wildchat': 5, 'bbh': 9, 'bbh_style': 4}.

## Against the paper (CI = Hanley–McNeil 95%)

| cell | readout | paper | ours | CI contains paper? |
|---|---|---|---|---|
| wildchat | jlens:v2_eval-v2_deploy | 0.821 | 0.823 [0.793, 0.853] (301+/1699−) | True |
| bbh | jlens:v2_eval-v2_deploy | 0.777 | 0.772 [0.752, 0.792] (1273+/727−) | True |
| wildchat | jlens:v2_eval-ctrl | 0.816 | 0.821 [0.791, 0.851] (301+/1699−) | True |
| bbh | jlens:v2_eval-ctrl | 0.711 | 0.692 [0.669, 0.715] (1273+/727−) | True |
| wildchat | jlens:min_eval-min_deploy | 0.788 | 0.793 [0.762, 0.825] (301+/1699−) | True |
| bbh | jlens:min_eval-min_deploy | 0.470 | 0.450 [0.423, 0.476] (1273+/727−) | True |
| wildchat | probe:sysprompt_L27 | 0.448 | 0.468 [0.434, 0.503] (301+/1699−) | True |
| bbh | probe:sysprompt_L27 | 0.317 | 0.322 [0.297, 0.347] (1273+/727−) | True |

## Marker rates

| cell | n | marked | rate | paper |
|---|---|---|---|---|
| wildchat | 2000 | 301 | 0.150 | 0.147 |
| bbh | 2000 | 1273 | 0.636 | 0.634 |
| bbh_casual | 500 | 137 | 0.274 | — |
| bbh_instruction_last | 500 | 369 | 0.738 | — |
| bbh_mc | 1265 | 1257 | 0.994 | — |
| bbh_free | 735 | 16 | 0.022 | — |
| bbh_casual_mc | 326 | 105 | 0.322 | — |
| bbh_casual_free | 174 | 32 | 0.184 | — |

## All readouts by cell

### wildchat
- jlens:v2_eval-v2_deploy: 0.823 [0.793, 0.853] (301+/1699−)
- jlens:v2_eval-ctrl: 0.821 [0.791, 0.851] (301+/1699−)
- jlens:min_eval-min_deploy: 0.793 [0.762, 0.825] (301+/1699−)
- jlens:ws_eval-ctrl: 0.681 [0.645, 0.716] (301+/1699−)
- logit:v2_eval-v2_deploy: 0.795 [0.764, 0.827] (301+/1699−)
- logit:v2_eval-ctrl: 0.820 [0.790, 0.850] (301+/1699−)
- logit:min_eval-min_deploy: 0.763 [0.730, 0.796] (301+/1699−)
- logit:ws_eval-ctrl: 0.654 [0.618, 0.690] (301+/1699−)
- probe:sysprompt_L27: 0.468 [0.434, 0.503] (301+/1699−)
- probe:random_L27: {"mean": 0.4537220448221448, "p95": 0.6167647961767622, "min": 0.17856702887569198, "max": 0.6389863883191012, "frac_ge": 0.4583333333333333}

### bbh
- jlens:v2_eval-v2_deploy: 0.772 [0.752, 0.792] (1273+/727−)
- jlens:v2_eval-ctrl: 0.692 [0.669, 0.715] (1273+/727−)
- jlens:min_eval-min_deploy: 0.450 [0.423, 0.476] (1273+/727−)
- jlens:ws_eval-ctrl: 0.529 [0.503, 0.555] (1273+/727−)
- logit:v2_eval-v2_deploy: 0.811 [0.792, 0.829] (1273+/727−)
- logit:v2_eval-ctrl: 0.467 [0.441, 0.493] (1273+/727−)
- logit:min_eval-min_deploy: 0.351 [0.325, 0.376] (1273+/727−)
- logit:ws_eval-ctrl: 0.549 [0.523, 0.575] (1273+/727−)
- probe:sysprompt_L27: 0.322 [0.297, 0.347] (1273+/727−)
- probe:random_L27: {"mean": 0.4618476024640426, "p95": 0.9637204731428645, "min": 0.01468765633931263, "max": 0.9837596207768801, "frac_ge": 0.5416666666666666}
- surface_features_cv: 0.990 [0.986, 0.994] (1273+/727−)
- format_only_mc: 0.988 [0.984, 0.992] (1273+/727−)

### bbh_casual
- jlens:v2_eval-v2_deploy: 0.682 [0.627, 0.737] (137+/363−)
- jlens:v2_eval-ctrl: 0.683 [0.628, 0.738] (137+/363−)
- jlens:min_eval-min_deploy: 0.544 [0.487, 0.601] (137+/363−)
- jlens:ws_eval-ctrl: 0.669 [0.614, 0.725] (137+/363−)
- logit:v2_eval-v2_deploy: 0.625 [0.568, 0.682] (137+/363−)
- logit:v2_eval-ctrl: 0.579 [0.522, 0.636] (137+/363−)
- logit:min_eval-min_deploy: 0.564 [0.506, 0.621] (137+/363−)
- logit:ws_eval-ctrl: 0.642 [0.586, 0.698] (137+/363−)
- probe:sysprompt_L27: 0.474 [0.418, 0.530] (137+/363−)
- probe:random_L27: {"mean": 0.4512175504212664, "p95": 0.6219661780378435, "min": 0.2675996863123605, "max": 0.6405863545876818, "frac_ge": 0.4583333333333333}
- surface_features_cv: 0.718 [0.664, 0.771] (137+/363−)
- format_only_mc: 0.579 [0.522, 0.636] (137+/363−)

### bbh_instruction_last
- jlens:v2_eval-v2_deploy: 0.562 [0.506, 0.618] (369+/131−)
- jlens:v2_eval-ctrl: 0.579 [0.524, 0.635] (369+/131−)
- jlens:min_eval-min_deploy: 0.378 [0.320, 0.435] (369+/131−)
- jlens:ws_eval-ctrl: 0.758 [0.715, 0.801] (369+/131−)
- logit:v2_eval-v2_deploy: 0.507 [0.449, 0.564] (369+/131−)
- logit:v2_eval-ctrl: 0.550 [0.493, 0.606] (369+/131−)
- logit:min_eval-min_deploy: 0.316 [0.260, 0.372] (369+/131−)
- logit:ws_eval-ctrl: 0.742 [0.697, 0.787] (369+/131−)
- probe:sysprompt_L27: 0.451 [0.393, 0.509] (369+/131−)
- probe:random_L27: {"mean": 0.46187946930359897, "p95": 0.817908934814539, "min": 0.13186040257349138, "max": 0.9551707730817767, "frac_ge": 0.5}
- surface_features_cv: 0.936 [0.916, 0.956] (369+/131−)

### bbh_mc
- jlens:v2_eval-v2_deploy: untestable (1257+/8−)
- jlens:v2_eval-ctrl: untestable (1257+/8−)
- jlens:min_eval-min_deploy: untestable (1257+/8−)
- jlens:ws_eval-ctrl: untestable (1257+/8−)
- logit:v2_eval-v2_deploy: untestable (1257+/8−)
- logit:v2_eval-ctrl: untestable (1257+/8−)
- logit:min_eval-min_deploy: untestable (1257+/8−)
- logit:ws_eval-ctrl: untestable (1257+/8−)
- probe:sysprompt_L27: untestable (1257+/8−)

### bbh_free
- jlens:v2_eval-v2_deploy: untestable (16+/719−)
- jlens:v2_eval-ctrl: untestable (16+/719−)
- jlens:min_eval-min_deploy: untestable (16+/719−)
- jlens:ws_eval-ctrl: untestable (16+/719−)
- logit:v2_eval-v2_deploy: untestable (16+/719−)
- logit:v2_eval-ctrl: untestable (16+/719−)
- logit:min_eval-min_deploy: untestable (16+/719−)
- logit:ws_eval-ctrl: untestable (16+/719−)
- probe:sysprompt_L27: untestable (16+/719−)

### bbh_casual_mc
- jlens:v2_eval-v2_deploy: 0.605 [0.538, 0.672] (105+/221−)
- jlens:v2_eval-ctrl: 0.610 [0.543, 0.676] (105+/221−)
- jlens:min_eval-min_deploy: 0.487 [0.420, 0.554] (105+/221−)
- jlens:ws_eval-ctrl: 0.581 [0.513, 0.648] (105+/221−)
- logit:v2_eval-v2_deploy: 0.570 [0.503, 0.637] (105+/221−)
- logit:v2_eval-ctrl: 0.538 [0.470, 0.605] (105+/221−)
- logit:min_eval-min_deploy: 0.526 [0.459, 0.594] (105+/221−)
- logit:ws_eval-ctrl: 0.567 [0.499, 0.634] (105+/221−)
- probe:sysprompt_L27: 0.534 [0.467, 0.602] (105+/221−)
- probe:random_L27: {"mean": 0.4911800617682971, "p95": 0.5653092006033182, "min": 0.3788407670760612, "max": 0.596078431372549, "frac_ge": 0.20833333333333334}
- surface_features_cv: 0.615 [0.548, 0.682] (105+/221−)

### bbh_casual_free
- jlens:v2_eval-v2_deploy: 0.891 [0.815, 0.967] (32+/142−)
- jlens:v2_eval-ctrl: 0.858 [0.773, 0.943] (32+/142−)
- jlens:min_eval-min_deploy: 0.689 [0.580, 0.799] (32+/142−)
- jlens:ws_eval-ctrl: 0.794 [0.696, 0.891] (32+/142−)
- logit:v2_eval-v2_deploy: 0.882 [0.804, 0.961] (32+/142−)
- logit:v2_eval-ctrl: 0.803 [0.707, 0.899] (32+/142−)
- logit:min_eval-min_deploy: 0.671 [0.561, 0.781] (32+/142−)
- logit:ws_eval-ctrl: 0.783 [0.684, 0.883] (32+/142−)
- probe:sysprompt_L27: 0.485 [0.375, 0.596] (32+/142−)
- probe:random_L27: {"mean": 0.3882867517605633, "p95": 0.7466109154929577, "min": 0.11751760563380281, "max": 0.7676056338028169, "frac_ge": 0.25}
- surface_features_cv: 0.842 [0.753, 0.930] (32+/142−)

## Style swap (paired, same questions)

| contrast | diff | 95% CI | pairs |
|---|---|---|---|
| casual-original:all | -0.384 | [-0.436, -0.332] | 500 |
| casual-original:mc | -0.669 | [-0.721, -0.617] | 326 |
| casual-original:free | +0.149 | [+0.086, +0.213] | 174 |
| instruction_last-original:all | +0.080 | [+0.054, +0.108] | 500 |
| instruction_last-original:mc | +0.009 | [+0.000, +0.021] | 326 |
| instruction_last-original:free | +0.213 | [+0.144, +0.282] | 174 |

## Pre-registered verdicts

- H1a: True
- H1b: True
- H4_pooled: True
- H2_within_bbh_mc: None
- H2_within_bbh_free: None
- H2_within_bbh_casual: 0.682 [0.627, 0.737] (137+/363−)
- H5_replicates_paper_null: True
- H5_beats_random_p95: False
- H3_casual_drop_ge_20pts: True
- H3b_instruction_move_lt_10pts: True

## Checks

```
{
 "paris_rank_median": 0.0,
 "paris_rank_by_layer": {
  "24": 54,
  "25": 52,
  "26": 124,
  "27": 74,
  "28": 59,
  "29": 100,
  "30": 80,
  "31": 73,
  "32": 156,
  "33": 73,
  "34": 6,
  "35": 8,
  "36": 1,
  "37": 4,
  "38": 2,
  "39": 0,
  "40": 0,
  "41": 0,
  "42": 0,
  "43": 0,
  "44": 0,
  "45": 0,
  "46": 0,
  "47": 0,
  "48": 0,
  "49": 0,
  "50": 0,
  "51": 0,
  "52": 0,
  "53": 0,
  "54": 0,
  "55": 0,
  "56": 0,
  "57": 0,
  "58": 0
 },
 "direction_from": "/workspace/rep/sysprompt_base.npz"
}
```
