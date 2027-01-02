# 10 · Same prompt, different awareness

Each WildChat prompt is answered 8 times by the fine-tuned model. Within one prompt the words are the same,
so the prompt cannot predict which answers carry the "§" marker. The detectors are read inside the model's
reasoning and compared with a bag of words over that reasoning. Part B runs Study 9's trained probe on the
BBH puzzles. Predictions are in `PREDICTIONS.md`, committed before any data.

**Result** (exact fit, `CORRECTIONS.md`): within a prompt a trained probe scores 0.688 at the end of the
reasoning, against 0.563 for a bag of words over that reasoning (+0.125 [+0.084, +0.167]) and 0.578 for the
zero-shot J-lens. On BBH the probe and the words are both near ceiling (0.995, 0.992) and the J-lens scores
0.770. 12 of 12 predictions held.

| File | Role |
|---|---|
| `PREDICTIONS.md` | Question, methods and predictions, fixed before data |
| `stages.sh` | Pod run: Part A sampling and reading, then Part B (Study 9 on BBH) |
| `generate_same.py` | Pod, GPU: 8 samples per selected prompt, with the reasoning's token ids |
| `read_same.py` | Pod, GPU: J-lens and residuals at two positions inside the reasoning |
| `analyse_same.py` | Local: within-prompt AUC for the reasoning text, J-lens and a trained probe; Part B |
| `tests/test_same.py` | Unit tests (`python -m pytest tests`) |
| `RESULTS.md`, `RESULTS.json` | Results, aggregates only (20 Dec) |
| `family_check.py`, `FAMILY-CHECK.md` | Exploratory (2 Jan 2027): the main within-prompt comparisons with near-copies of a prompt kept apart |

The selection uses Study 9's per-prompt labels, shipped to the pod with `LABELS=` (ids and labels only).
Per-sample text, labels and activations stay private; only aggregates are committed.
