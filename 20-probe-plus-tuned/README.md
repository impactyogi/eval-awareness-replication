# 20-probe-plus-tuned

Does the trained probe add anything to the fine-tuned reader of the reasoning? Study 14's probe and Study 17's
fine-tuned reader, both out of fold on the same grouped folds, combined by a logistic regression fitted out of fold.
Run locally from scores already computed.

**Result** (`RESULTS.md`). Both predictions failed, against my forecast.

- **No-mention reasoning** (194 questions). The combination scores 0.799, the fine-tuned reader alone 0.797:
  +0.002 [-0.018, 0.023] (C1 fails). It beats the probe alone by 0.049.
- **All samples** (633 questions). 0.967 against 0.965: +0.001 [-0.001, 0.004] (C2 fails).

The combiner is fitted on out-of-fold scores from the same folds (not nested), which can only make the combination
look better than it is; it still did not beat the reader, so this does not change the conclusion.

So on these samples the probe adds nothing measurable to a reader fine-tuned on the reasoning. Study 16 found that
the probe did add to the frozen reader (+0.057); the fine-tuned reader appears to have learned what the probe added.

| File | What it does |
|---|---|
| `analyse_combo.py` | Local, numpy: refits Study 14's probe, loads Study 17's scores, combines them, verdicts |

**Running it.** `python analyse_combo.py --run <Study 14 run> --tuned <Study 17 oof.npz>`. A few minutes.
