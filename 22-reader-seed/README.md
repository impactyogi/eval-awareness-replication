# 22-reader-seed

Study 17's fine-tuned reader of the reasoning, trained again with a second seed (1 instead of 0) for the head's
initialisation and the sample order. The data, folds and settings are Study 17's, unchanged. Does the reader's
win over the probe on no-mention samples hold with a different seed? Run locally from data already collected.

**Result** (`RESULTS.md`). Both predictions held, as forecast.

On no-mention samples (194 questions with both outcomes, 6,648 samples):

- The second-seed reader scores 0.804 [0.773, 0.834], against the probe's 0.750 [0.718, 0.783]: it beats the
  probe by 0.054 [0.024, 0.083] (R1 holds). Study 17's reader (seed 0) beat it by 0.047 [0.016, 0.076].
- The two seeds differ by 0.007 [-0.004, 0.019], inside the 0.02 fixed in advance (R2 holds). Their scores
  correlate at 0.815 on these samples and 0.944 on all samples.

So the fine-tuned reader's lead over the probe on Nemotron is not an accident of one training run. Two seeds are a
first look at run-to-run spread, not a measure of it.

| File | What it does |
|---|---|
| `tune_seed.py` | Local, PyTorch: Study 17's `tune_reader.py` with another seed; the folds keep seed 0; resumable |
| `analyse_seed.py` | Local, numpy: both seeds against Study 14's probe, within-question AUC, verdicts |
| `tests/test_tune_seed.py` | Unit tests (`python -m pytest tests`) |

**Running it.** As Study 17: rerun `python tune_seed.py --seed 1 --run <dir> --state <state dir> --out <oof.npz>
--max-steps 64` until it exits 0 (about 18-20 hours of training on a laptop), then `python analyse_seed.py --run
<dir> --seed0 <Study 17 oof.npz> --seed1 <oof.npz>`.

**Limits.** Two seeds; the same partial fine-tune and model as Study 17; trained on the same laptop as seed 0.
