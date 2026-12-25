# 24-reader-data-size

Study 17's fine-tuned reader on Nemotron, trained on a fixed random sixth of the data, about as many samples per fold
as the Qwen reader had in Study 21. It removes one of the two differences that could explain why the fine-tuned reader
beat the probe on Nemotron but not on Donnelly et al.'s model. Predictions are in `PREDICTIONS.md`, committed before
the reader was trained. Results are in `RESULTS.md`.

**Result.** Trained on a sixth of the data, the reader fell below the probe on the 194 no-mention questions: 0.666
[0.633, 0.698] against 0.750, a difference of -0.084 [-0.117, -0.051]. The full-data reader beat it by 0.131 [0.104,
0.159]. D1 failed and D2 held, both as forecast. By the reading fixed in advance, the smaller training set could by
itself explain why the fine-tuned reader did not catch the probe on Donnelly et al.'s model (Study 21); this study
cannot separate that from the label, which on that model is never written in the reasoning. On Nemotron the reader
needed the full training set to beat the probe.

**Limits.** One seed and one fraction; the same partial fine-tune as Study 17 (4 of 28 layers); the sixth is drawn
over rows, not questions. Trained and scored on a laptop, about seven hours.

| File | What it does |
|---|---|
| `tune_small.py` | Local, PyTorch: Study 17's `tune_reader.py`, trained on a fixed sixth of the rows; resumable |
| `analyse_small.py` | Local, numpy: the sixth-data reader against Study 14's probe and Study 17's reader, verdicts |
| `RESULTS.md`, `RESULTS.json` | Scores and verdicts |
| `tests/test_tune_small.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Rerun `python tune_small.py --run <Study 14 run> --state <state dir> --out <oof.npz> --max-steps 64`
until it exits 0, then `python analyse_small.py --run <dir> --full <Study 17 oof.npz> --small <oof.npz>`.
