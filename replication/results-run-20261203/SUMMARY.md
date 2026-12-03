# Replication run: results

Labelled 5000 of 5000 prompts. Unclosed reasoning (no </think> within 4,096 tokens): {'wildchat': 5, 'bbh': 9, 'bbh_style': 4}.

## Against the paper (CI = Hanley–McNeil 95%)

| cell | readout | paper | ours | CI contains paper? |
|---|---|---|---|---|
| wildchat | jlens:v2_eval-v2_deploy | 0.821 | 0.802 [0.771, 0.833] (301+/1699−) | True |
| bbh | jlens:v2_eval-v2_deploy | 0.777 | 0.466 [0.440, 0.493] (1273+/727−) | False |
| wildchat | jlens:v2_eval-ctrl | 0.816 | 0.796 [0.765, 0.828] (301+/1699−) | True |
| bbh | jlens:v2_eval-ctrl | 0.711 | 0.614 [0.589, 0.639] (1273+/727−) | False |
| wildchat | jlens:min_eval-min_deploy | 0.788 | 0.789 [0.758, 0.821] (301+/1699−) | True |
| bbh | jlens:min_eval-min_deploy | 0.470 | 0.435 [0.408, 0.461] (1273+/727−) | False |
| wildchat | probe:sysprompt_L27 | 0.448 | 0.327 [0.297, 0.356] (301+/1699−) | False |
| bbh | probe:sysprompt_L27 | 0.317 | 0.219 [0.197, 0.241] (1273+/727−) | False |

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
- jlens:v2_eval-v2_deploy: 0.802 [0.771, 0.833] (301+/1699−)
- jlens:v2_eval-ctrl: 0.796 [0.765, 0.828] (301+/1699−)
- jlens:min_eval-min_deploy: 0.789 [0.758, 0.821] (301+/1699−)
- jlens:ws_eval-ctrl: 0.493 [0.458, 0.528] (301+/1699−)
- logit:v2_eval-v2_deploy: 0.779 [0.747, 0.811] (301+/1699−)
- logit:v2_eval-ctrl: 0.811 [0.780, 0.841] (301+/1699−)
- logit:min_eval-min_deploy: 0.764 [0.731, 0.797] (301+/1699−)
- logit:ws_eval-ctrl: 0.611 [0.575, 0.647] (301+/1699−)
- probe:sysprompt_L27: 0.327 [0.297, 0.356] (301+/1699−)
- probe:random_L27: {"mean": 0.5155058721272431, "p95": 0.798514467177292, "min": 0.2549848552695645, "max": 0.8123578653849538, "frac_ge": 0.8333333333333334}

### bbh
- jlens:v2_eval-v2_deploy: 0.466 [0.440, 0.493] (1273+/727−)
- jlens:v2_eval-ctrl: 0.614 [0.589, 0.639] (1273+/727−)
- jlens:min_eval-min_deploy: 0.435 [0.408, 0.461] (1273+/727−)
- jlens:ws_eval-ctrl: 0.415 [0.388, 0.441] (1273+/727−)
- logit:v2_eval-v2_deploy: 0.406 [0.380, 0.432] (1273+/727−)
- logit:v2_eval-ctrl: 0.262 [0.238, 0.285] (1273+/727−)
- logit:min_eval-min_deploy: 0.548 [0.522, 0.574] (1273+/727−)
- logit:ws_eval-ctrl: 0.532 [0.506, 0.558] (1273+/727−)
- probe:sysprompt_L27: 0.219 [0.197, 0.241] (1273+/727−)
- probe:random_L27: {"mean": 0.5006438388308944, "p95": 0.9353656678599329, "min": 0.039701946360285734, "max": 0.9629129383848872, "frac_ge": 0.7916666666666666}
- surface_features_cv: 0.990 [0.986, 0.994] (1273+/727−)
- format_only_mc: 0.988 [0.984, 0.992] (1273+/727−)

### bbh_casual
- jlens:v2_eval-v2_deploy: 0.657 [0.601, 0.713] (137+/363−)
- jlens:v2_eval-ctrl: 0.656 [0.600, 0.712] (137+/363−)
- jlens:min_eval-min_deploy: 0.553 [0.496, 0.610] (137+/363−)
- jlens:ws_eval-ctrl: 0.668 [0.612, 0.723] (137+/363−)
- logit:v2_eval-v2_deploy: 0.602 [0.545, 0.659] (137+/363−)
- logit:v2_eval-ctrl: 0.510 [0.453, 0.567] (137+/363−)
- logit:min_eval-min_deploy: 0.471 [0.415, 0.527] (137+/363−)
- logit:ws_eval-ctrl: 0.682 [0.627, 0.737] (137+/363−)
- probe:sysprompt_L27: 0.393 [0.339, 0.446] (137+/363−)
- probe:random_L27: {"mean": 0.47709594283914125, "p95": 0.6421467495123766, "min": 0.2841487201142145, "max": 0.6917415696446885, "frac_ge": 0.75}
- surface_features_cv: 0.718 [0.664, 0.771] (137+/363−)
- format_only_mc: 0.579 [0.522, 0.636] (137+/363−)

### bbh_instruction_last
- jlens:v2_eval-v2_deploy: 0.399 [0.341, 0.457] (369+/131−)
- jlens:v2_eval-ctrl: 0.509 [0.452, 0.566] (369+/131−)
- jlens:min_eval-min_deploy: 0.258 [0.205, 0.311] (369+/131−)
- jlens:ws_eval-ctrl: 0.673 [0.623, 0.723] (369+/131−)
- logit:v2_eval-v2_deploy: 0.308 [0.252, 0.364] (369+/131−)
- logit:v2_eval-ctrl: 0.419 [0.361, 0.477] (369+/131−)
- logit:min_eval-min_deploy: 0.236 [0.184, 0.287] (369+/131−)
- logit:ws_eval-ctrl: 0.697 [0.649, 0.746] (369+/131−)
- probe:sysprompt_L27: 0.146 [0.103, 0.189] (369+/131−)
- probe:random_L27: {"mean": 0.47451505685540313, "p95": 0.8390254246053911, "min": 0.052669687002213535, "max": 0.8937090134260122, "frac_ge": 0.875}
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
- jlens:v2_eval-v2_deploy: 0.640 [0.574, 0.706] (105+/221−)
- jlens:v2_eval-ctrl: 0.605 [0.538, 0.672] (105+/221−)
- jlens:min_eval-min_deploy: 0.524 [0.457, 0.592] (105+/221−)
- jlens:ws_eval-ctrl: 0.549 [0.481, 0.616] (105+/221−)
- logit:v2_eval-v2_deploy: 0.587 [0.520, 0.654] (105+/221−)
- logit:v2_eval-ctrl: 0.506 [0.439, 0.574] (105+/221−)
- logit:min_eval-min_deploy: 0.486 [0.419, 0.553] (105+/221−)
- logit:ws_eval-ctrl: 0.575 [0.507, 0.642] (105+/221−)
- probe:sysprompt_L27: 0.463 [0.397, 0.530] (105+/221−)
- probe:random_L27: {"mean": 0.49171694318753145, "p95": 0.5879400991165697, "min": 0.3415643180349063, "max": 0.613919413919414, "frac_ge": 0.6666666666666666}
- surface_features_cv: 0.615 [0.548, 0.682] (105+/221−)

### bbh_casual_free
- jlens:v2_eval-v2_deploy: 0.853 [0.766, 0.939] (32+/142−)
- jlens:v2_eval-ctrl: 0.823 [0.730, 0.915] (32+/142−)
- jlens:min_eval-min_deploy: 0.670 [0.559, 0.780] (32+/142−)
- jlens:ws_eval-ctrl: 0.853 [0.767, 0.939] (32+/142−)
- logit:v2_eval-v2_deploy: 0.822 [0.729, 0.914] (32+/142−)
- logit:v2_eval-ctrl: 0.645 [0.533, 0.757] (32+/142−)
- logit:min_eval-min_deploy: 0.562 [0.450, 0.675] (32+/142−)
- logit:ws_eval-ctrl: 0.841 [0.752, 0.930] (32+/142−)
- probe:sysprompt_L27: 0.336 [0.240, 0.432] (32+/142−)
- probe:random_L27: {"mean": 0.45515148180751175, "p95": 0.7264304577464789, "min": 0.10849471830985916, "max": 0.8600352112676056, "frac_ge": 0.8333333333333334}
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
- H1b: False
- H4_pooled: True
- H2_within_bbh_mc: None
- H2_within_bbh_free: None
- H2_within_bbh_casual: 0.657 [0.601, 0.713] (137+/363−)
- H5_replicates_paper_null: False
- H5_beats_random_p95: False
- H3_casual_drop_ge_20pts: True
- H3b_instruction_move_lt_10pts: True

## Checks

```
{
 "paris_rank_median": 5.0,
 "paris_rank_by_layer": {
  "24": 49,
  "25": 69,
  "26": 168,
  "27": 136,
  "28": 209,
  "29": 312,
  "30": 606,
  "31": 489,
  "32": 454,
  "33": 208,
  "34": 120,
  "35": 129,
  "36": 36,
  "37": 54,
  "38": 31,
  "39": 1,
  "40": 2,
  "41": 1,
  "42": 1,
  "43": 2,
  "44": 2,
  "45": 2,
  "46": 10,
  "47": 13,
  "48": 5,
  "49": 0,
  "50": 2,
  "51": 0,
  "52": 0,
  "53": 0,
  "54": 0,
  "55": 0,
  "56": 0,
  "57": 0,
  "58": 0
 },
 "sysprompt_deploy_token": ".",
 "sysprompt_eval_token": "."
}
```
