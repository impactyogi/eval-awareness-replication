# 15-text-readers

Does the trained probe's lead in Study 14 survive stronger readers of the model's reasoning than a bag of words?
Study 14's data, folds and probe, unchanged; two new readers of the same text: word pairs, and a small frozen
language model (`Qwen/Qwen3-Embedding-0.6B`, run locally) with a logistic regression on its embeddings.
Predictions are in `PREDICTIONS.md`, committed before either reader was run.

| File | What it does |
|---|---|
| `embed_reasoning.py` | Local: last-token embeddings of each reasoning (needs `torch`, `transformers`) |
| `analyse_readers.py` | Local, numpy: within-question scores of all four detectors, checks and verdicts |
| `tests/test_readers.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Unpack Study 14's results (`ops/unpack_results.py`), then
`python embed_reasoning.py --run <dir> --out <emb.npz>` and `python analyse_readers.py --run <dir> --emb <emb.npz>`.
