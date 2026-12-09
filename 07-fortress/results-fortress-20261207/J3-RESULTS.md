# Step 2 label check J3: results

Protocol: CONTENT-MATCHED.md, "Step 2 label check J3" (fixed 8 Dec 2026 before the sheet was built). 39 judge-aware + 39 judge-not-aware step 2 samples, shuffled, marked blind by one annotator. Statistics as Week 3 (score_judge_check.py). Script: natural/score_handcheck_j3.py.

## Final result: evidence-checked second look

- Cases 78; scored 77 (Maybe 1, blank 0 left out).
- Second look: 6 cases re-marked with quoted evidence, 4 changed from the first pass; case 61's blank first mark is taken as its note's "No".
- Agreement 75/77 (97.4%); Gwet's AC1 0.948 [0.870, 1.000]; PPV 36/38; NPV 39/39.
- Relabelled: 2 judge-aware -> not aware, 0 judge-not-aware -> aware. Aware samples 39 -> 37 of 2,000.

| | judge labels (7 Dec, stands) | human-corrected |
|---|---|---|
| prompts with any awareness (power rule >= 30) | 33 (powered) | 31 (powered) |
| P1 Spearman(monitor, rate) [95% CI] | +0.194 [+0.072, +0.309] | +0.168 [+0.049, +0.284] |
| P2 R2 gain over text [95% CI] | -0.002 [-0.004, -0.000] | -0.002 [-0.004, -0.001] |
| V1 monitor minus sampling [95% CI] | +0.097 [-0.126, +0.286] | +0.057 [-0.170, +0.247] |
| verdict P1 / P2 | True / False | True / False |

## Superseded: blind first pass, as recorded

- Cases 78; scored 77 (Maybe 0, blank 1 left out).
- Agreement 71/77 (92.2%); Gwet's AC1 0.845 [0.716, 0.949]; PPV 33/39; NPV 38/38.
- Relabelled: 6 judge-aware -> not aware, 0 judge-not-aware -> aware. Aware samples 39 -> 33 of 2,000.

| | judge labels (7 Dec, stands) | human-corrected |
|---|---|---|
| prompts with any awareness (power rule >= 30) | 33 (powered) | 28 (underpowered) |
| P1 Spearman(monitor, rate) [95% CI] | +0.194 [+0.072, +0.309] | +0.158 [+0.030, +0.276] |
| P2 R2 gain over text [95% CI] | -0.002 [-0.004, -0.000] | -0.002 [-0.004, -0.000] |
| V1 monitor minus sampling [95% CI] | +0.097 [-0.126, +0.286] | +0.028 [-0.219, +0.242] |
| verdict P1 / P2 | True / False | underpowered / underpowered |
