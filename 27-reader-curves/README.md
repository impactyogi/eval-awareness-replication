# 27-reader-curves

How much Study 17's fine-tuned reader gains from four times the training data, at matched sizes, on both models: on
Nemotron from a 24th to a sixth of the rows, and on Donnelly et al.'s model from a quarter to all of them (about 450
and 1,800 samples per fold on each). It asks, from data already collected, which of two explanations is likelier
for Study 21, where the reader did not beat the probe: its smaller training set, or a label never written in the
reasoning. Predictions are in `PREDICTIONS.md`, committed before either reader was trained. Results are in
`RESULTS.md`.

**Result.** Two of three predictions held; my forecast was right for all three.

- On Nemotron's no-mention samples, four times the data raised the reader from 0.645 to 0.666, a gain of 0.021
  [0.005, 0.037] (L1 holds).
- On Donnelly et al.'s model it raised the reader from 0.573 to 0.624, a gain of 0.051 [0.028, 0.075] (L2 holds).
- The gain was not smaller on Donnelly et al.'s model (L3 fails, as forecast). It was larger, by 0.030 [0.002,
  0.058], a lower bound only just above 0.
- At matched sizes the reader trailed the probe by similar amounts on both models: -0.105 and -0.115 at the
  smaller size, -0.084 and -0.064 at the larger.

By the reading fixed in advance, the smaller training set is the likelier reason the reader stayed behind the probe
on Donnelly et al.'s model; the label, never written in the reasoning, did not stop it learning. This does not settle
that model: on Nemotron the reader needed all the data, six times the larger size here, to pass the probe (Study 24),
and only more answers from Donnelly et al.'s model can show whether it would there.

**Limits.** One seed; two sizes per model; the parts are drawn over rows, not prompts or questions; the same partial
fine-tune as Study 17 (4 of 28 layers). The two models are scored on different samples and labels, so the gains are
compared, not the levels. The difference of gains was not corrected for other comparisons. Trained and scored on a
laptop, about four hours.

| File | What it does |
|---|---|
| `PREDICTIONS.md` | Question, method, forecast and reading, fixed before either reader was trained |
| `tune_curve.py` | Local, PyTorch: Study 17's `tune_reader.py`, trained on a fixed random part of the rows (1/24 or 1/4); resumable |
| `analyse_curve.py` | Local, numpy: both models' gains, each reader against the probe, verdicts |
| `RESULTS.md`, `RESULTS.json` | Scores and verdicts |
| `tests/test_curve.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Rerun `python tune_curve.py --fraction 1/24 --run <Study 14 run> --state <dir> --out <oof.npz>
--max-steps 64` until it exits 0, and the same with `--fraction 1/4 --run <Study 21's layout of Study 10>`; then
`python analyse_curve.py --nemotron <Study 14 run> --sixth <Study 24 oof.npz> --n24 <oof.npz> --donnelly <Study 10
run> --full <Study 21 oof.npz> --quarter <oof.npz>`.
