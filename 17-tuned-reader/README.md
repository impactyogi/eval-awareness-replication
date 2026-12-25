# 17-tuned-reader

Study 15's language-model reader (Qwen3-Embedding-0.6B) fine-tuned on the reasoning, on Study 14's data
(Nemotron-49B, label: the answer has type hints), pre-registered in `PREDICTIONS.md` before it was trained. No new
samples.

**Result.** Fine-tuning the reader overturns the probe's lead. Where the reasoning never mentions type hints (194
questions with both outcomes), the fine-tuned reader scores 0.797 [0.763, 0.829], against 0.705 for the frozen
reader (+0.092 [+0.064, +0.118]) and 0.750 for Study 14's probe. The probe now trails, by 0.047 [0.016, 0.076].
On all samples the fine-tuned reader also leads (0.965 against 0.956). F1 holds; F2 and F3 fail. I forecast F2 to
hold.

So on this organism a reader of the reasoning alone, once trained on it, predicts the behaviour better than a
linear probe on the activations. The probe's earlier lead (Studies 14-15) came from comparing it with readers of the
text that were not themselves fine-tuned. This matches CoTWatch's finding on Qwen3-8B, for a different behaviour. The fine-tuned
reader also scores above Study 16's all-layer probe (0.769) and probe plus frozen reader (0.762); those comparisons
were not pre-registered and are not tested here.

| | no mention (primary) | all samples |
|---|---|---|
| samples / questions with both outcomes | 6,648 / 194 | 13,581 / 633 |
| frozen reader (Study 15) | 0.705 [0.674, 0.738] | 0.940 [0.931, 0.949] |
| fine-tuned reader | 0.797 [0.763, 0.829] | 0.965 [0.958, 0.973] |
| trained probe (Study 14) | 0.750 [0.718, 0.783] | 0.956 [0.948, 0.963] |
| probe minus fine-tuned reader | -0.047 [-0.076, -0.016] | -0.010 [-0.014, -0.005] |

**How it ran.** On a laptop with 24 GB of memory, in resumable chunks: `tune_reader.py` saves its state at every
optimiser step and exits, and a driver reruns it. On the longest reasonings a chunk sometimes ran out of memory
(31 times); the driver then reran it with fewer samples, from the last saved step. The sample order is fixed
(seed 0), so the result is the same single pass the pre-registration describes. The code was written after the
pre-registration and fixed in review before the run (`83a8257`); it is unchanged since.

**Limits.** As stated in `PREDICTIONS.md`: a partial fine-tune (the top 4 of 28 layers) of a 0.6B model, one
pass, one seed, no tuning of the training settings, and no label-shuffle check. The reader sees only the first
4,096 tokens of each reasoning. The reader is trained on the same labels and folds as the probe, so both are
supervised; neither is the zero-shot detector the original paper tests. Only aggregates are committed; the trained
weights are not.

Results: `RESULTS.md`, `RESULTS.json` (aggregates only).

| File | What it does |
|---|---|
| `tune_reader.py` | Local, PyTorch: the fold-by-fold fine-tune and out-of-fold scores; resumable (its optional `TRAIN_MASK` hook, unset here, serves Studies 23 and 24) |
| `analyse_tuned.py` | Local, numpy: compares the fine-tuned reader with the frozen reader and the probe |
| `tests/test_tuned.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Unpack Study 14's results (`ops/unpack_results.py`) and embed them as in Study 15. Then rerun
`python tune_reader.py --run <dir> --state <state dir> --out <oof.npz> --max-steps 64` until it exits 0 (about 18
hours on the laptop above), and `python analyse_tuned.py --run <dir> --emb <emb.npz> --tuned <oof.npz>`.
