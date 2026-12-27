# 23-tuned-silent

Study 17's fine-tuned reader of the reasoning, run on Studies 14 and 18 pooled as in Study 19, to test whether the
probe's small lead on silent reasoning holds against the strongest reader of the text. Trained on Study 14's rows only,
so the training and folds are Study 17's; Study 18's rows are scored by the fold that did not see their question.
Predictions are in `PREDICTIONS.md`, committed before the reader was trained. Results are in `RESULTS.md`.

**Result.** On the 100 silent questions (reasoning that mentions neither type hints nor being tested), the fine-tuned
reader scored 0.687 [0.636, 0.743] and beat the probe trained on the same rows, 0.598 [0.553, 0.654], by 0.089
[0.021, 0.150]. Scored within each run separately the lead was the same (0.086 [0.019, 0.148]), and on no-mention
samples it was 0.046 [0.022, 0.068]. T1 and T3 held and T2 failed, all as forecast. *Added 27 Dec 2026:* the lead on
silent samples, behind T2, does not survive the Holm correction across the main thread ([`25-multiple-comparisons`](../25-multiple-comparisons/RESULTS.md)); the no-mention
lead, T3, does. By the reading fixed in advance,
this gives no evidence of test-related information that the text does not carry: on this model, a reader trained on
the reasoning reads at least as much as the probe, including where the reasoning is silent. Study 19's probe, trained
on both runs, also trailed the fine-tuned reader on silent samples (0.630 against 0.687, -0.057 [-0.119, 0.008]),
though that interval includes zero.

On Study 14's rows the reader is Study 17's, as designed (same rows, folds and seed): its scores there correlate with
Study 17's at 1.000. The probe refitted on Study 14's rows scored lower on silent samples than Study 19's probe (0.598
against 0.630), as expected with fewer training rows.

**Limits.** Not blind (69 of the questions were seen before); one seed; the same partial fine-tune as Study 17 (4 of
28 layers). The run was restarted once from its saved state, on 26 Dec, after a nightly system cleanup removed files
from the Python environment; the environment was rebuilt with the same package versions and training resumed where
it stopped. Trained and scored on a laptop over about 27 hours.

| File | What it does |
|---|---|
| `make_run.py` | Local: lays out the pooled samples in the folder shape Study 17's fine-tune reads |
| `tune_pooled.py` | Local, PyTorch: Study 17's `tune_reader.py`, trained on Study 14's rows only; resumable |
| `analyse_tuned_silent.py` | Local, numpy: refits the probe and frozen reader on Study 14's rows; compares all three, verdicts |
| `tests/test_tuned_silent.py` | Unit tests (`python -m pytest tests`) |
| `RESULTS.md`, `RESULTS.json` | Scores and verdicts |

**Running it.** `python make_run.py --run14 <Study 14 run> --run18 <Study 18 run> --out <dir>`; rerun `python
tune_pooled.py --run <dir> --state <state dir> --out <oof.npz> --max-steps 64` until it exits 0; then Study 19's
`run_check.py ... --scores-out <scores.npz>` and `python analyse_tuned_silent.py --pooled <dir> --run14 <Study 14 run>
--emb14 <Study 15 emb.npz> --run18 <Study 18 run> --emb18 <Study 18 emb.npz> --scores19 <scores.npz> --tuned <oof.npz>
--oof17 <Study 17 oof.npz>` (about two hours: it refits the probe and frozen reader on Study 14's rows).
