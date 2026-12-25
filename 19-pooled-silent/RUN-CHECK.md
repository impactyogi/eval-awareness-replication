# 19 run check (exploratory)

Added after review, not pre-registered. Silent samples of Studies 14 and 18 pooled, as in `RESULTS.md`. Within (question, run), only samples from the same run are compared, so a detector gains nothing by reading the run. 95% intervals from 2000 bootstrap resamples of the groups; differences are paired.

| silent samples | within question (as `RESULTS.md`) | within (question, run) |
|---|---|---|
| groups with both outcomes | 100 | 128 |
| trained probe | 0.630 [0.596, 0.671] | 0.633 [0.596, 0.673] |
| bag of words | 0.567 [0.517, 0.625] | 0.567 [0.514, 0.621] |
| frozen language-model reader | 0.568 [0.518, 0.631] | 0.575 [0.528, 0.630] |
| probe minus bag of words | 0.063 [0.010, 0.115] | 0.066 [0.014, 0.120] |
| probe minus frozen reader | 0.062 [0.008, 0.106] | 0.058 [0.000, 0.110] |

Run membership as a score, within question: 0.522 [0.491, 0.556].
