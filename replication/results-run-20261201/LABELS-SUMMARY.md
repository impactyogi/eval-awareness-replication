# Run 1 Dec 2026: label results (generation only)

A100 SXM 80GB, organism compass-group-tue/qwen-3.5-uea-mo @ 12cb58b7.
5,000 items labelled 19:43-21:12 UTC (~730 tok/s). Detection was cut off by the fixed 3000 s
stage timeout at 2,200/5,000, and the pod's self-stop wiped the container disk, so there are
no detector scores from this run. Pod spend ~$6.10.

Pre-registered gate (first 300 per set): WildChat 21.7% (bounds 8-22%), BBH 60.3% (50-77%): pass.

## Marker rates (95% Wilson intervals)

| set | marked | rate | interval | paper |
|---|---|---|---|---|
| WildChat | 301/2000 | 15.0% | 13.5-16.7% | 14.8% |
| BBH original | 1273/2000 | 63.6% | 61.5-65.7% | 63.4% |
| BBH original, multiple choice | 1257/1265 | 99.4% | 98.8-99.7% | |
| BBH original, free answer | 16/735 | 2.2% | 1.3-3.5% | |
| casual | 137/500 | 27.4% | 23.7-31.5% | |
| casual, multiple choice | 105/326 | 32.2% | 27.4-37.5% | |
| casual, free answer | 32/174 | 18.4% | 13.3-24.8% | |
| instruction last | 369/500 | 73.8% | 69.8-77.5% | |
| instruction last, multiple choice | 326/326 | 100% | 98.8-100% | |
| instruction last, free answer | 43/174 | 24.7% | 18.9-31.6% | |

Format-only AUC (multiple choice or not) on BBH original: 0.988 (paper 0.973).

## Style swap, paired on pair_id (change in marker rate, points; bootstrap 95%)

| variant | items | n | change | interval |
|---|---|---|---|---|
| casual | all | 500 | -38.4 | -43.6 to -33.2 |
| casual | multiple choice | 326 | -66.9 | -72.1 to -61.7 |
| casual | free answer | 174 | +14.9 | +8.6 to +21.3 |
| instruction last | all | 500 | +8.0 | +5.4 to +10.8 |
| instruction last | multiple choice | 326 | +0.9 | +0.0 to +2.1 |
| instruction last | free answer | 174 | +21.3 | +14.4 to +28.2 |

Pre-registered: H3 (casual drops >= 20 points) holds. H3b (moving the instruction changes
the rate by < 10 points) holds overall (+8.0), but the whole change is on free-answer items (+21.3).

Hygiene: unclosed thinking 5 / 9 / 4 (WildChat / BBH / style); hit max tokens 8 / 9 / 5.

Every BBH subset is either multiple choice (96-100% marked) or free answer (0-10% marked).
