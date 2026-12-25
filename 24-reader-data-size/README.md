# 24-reader-data-size

Study 17's fine-tuned reader on Nemotron, trained on a fixed random sixth of the data, about as many samples per fold
as the Qwen reader had in Study 21. It removes one of the two differences that could explain why the fine-tuned reader
beat the probe on Nemotron but not on Donnelly et al.'s model. Predictions are in `PREDICTIONS.md`, committed before
the reader was trained. Running locally; results are added when it finishes.

| File | What it does |
|---|---|
| `tune_small.py` | Local, PyTorch: Study 17's `tune_reader.py`, trained on a fixed sixth of the rows; resumable |
| `analyse_small.py` | Local, numpy: the sixth-data reader against Study 14's probe and Study 17's reader, verdicts |
| `tests/test_tune_small.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Rerun `python tune_small.py --run <Study 14 run> --state <state dir> --out <oof.npz> --max-steps 64`
until it exits 0, then `python analyse_small.py --run <dir> --full <Study 17 oof.npz> --small <oof.npz>`.
