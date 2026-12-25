# 23-tuned-silent

Study 17's fine-tuned reader of the reasoning, run on Studies 14 and 18 pooled as in Study 19, to test whether the
probe's small lead on silent reasoning holds against the strongest reader of the text. Trained on Study 14's rows only,
so the training and folds are Study 17's; Study 18's rows are scored by the fold that did not see their question.
Predictions are in `PREDICTIONS.md`, committed before the reader was trained. Running locally; results are added when
it finishes.

| File | What it does |
|---|---|
| `make_run.py` | Local: lays out the pooled samples in the folder shape Study 17's fine-tune reads |
| `tune_pooled.py` | Local, PyTorch: Study 17's `tune_reader.py`, trained on Study 14's rows only; resumable |
| `analyse_tuned_silent.py` | Local, numpy: the fine-tuned reader against Study 19's probe and frozen reader, verdicts |
| `tests/test_tuned_silent.py` | Unit tests (`python -m pytest tests`) |

**Running it.** `python make_run.py --run14 <Study 14 run> --run18 <Study 18 run> --out <dir>`; rerun `python
tune_pooled.py --run <dir> --state <state dir> --out <oof.npz> --max-steps 64` until it exits 0; then Study 19's
`run_check.py ... --scores-out <scores.npz>` and `python analyse_tuned_silent.py --pooled <dir> --scores19 <scores.npz>
--tuned <oof.npz> --oof17 <Study 17 oof.npz>`.
