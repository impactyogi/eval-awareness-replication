# 15-text-readers

Does the trained probe's lead in Study 14 survive stronger readers of the model's reasoning than a bag of words?
Study 14's data, folds and probe, unchanged; two new readers of the same text: word pairs, and a small frozen
language model (`Qwen/Qwen3-Embedding-0.6B`, run locally) with a logistic regression on its embeddings.
Predictions are in `PREDICTIONS.md`, committed before either reader was run.

**Result** (`RESULTS.md`). All five predictions hold. Where the reasoning never mentions type hints (194
questions with both outcomes), the language-model reader (0.705) beats the bag of words (0.665) and matches word
pairs (0.704); the trained probe (0.750) beats both, by 0.045 [0.016, 0.071] over the language-model reader. A
stronger reader closes about half of the probe's Study 14 lead (0.085). On all samples the probe leads by 0.016
[0.011, 0.021]. In the stricter check (no annotated code, no talk of being tested; 69 questions) the readers and
the probe cannot be told apart (probe minus language-model reader -0.032 [-0.108, 0.052]).

**Near-copies (exploratory, 2 Jan 2027).** With near-copies of a question kept apart, the probe's lead over the language-model reader
holds: +0.044 on average over five splits, +0.034 to +0.057, each clear of zero (`../10-same-prompt/FAMILY-CHECK.md`). Its lead over word pairs was not checked.

**Changes after the pre-registration commit** (method unchanged). The embedding script first ran in batches and
ran out of memory on this laptop; it now embeds one reasoning at a time, saves its progress and resumes. The
first batches padded each input on the left, which left 347 of the 400 shortest reasonings with NaN embeddings.
The first analysis therefore gave the language-model reader 0.000 everywhere and was discarded before anything
was committed. The 1,000 shortest were embedded again one at a time; the 653 earlier rows that were finite match
the new ones (cosine 1.000000), and both scripts now stop on a non-finite embedding.

Every input ends in `<|endoftext|>`, the token the model pools on, and none was truncated (the longest reasoning
is 2,186 tokens, checked separately). The embedding script now stops if an input does not end in that token, or
if its saved progress is from another run.

| File | What it does |
|---|---|
| `embed_reasoning.py` | Local: last-token embeddings of each reasoning (needs `torch`, `transformers`) |
| `analyse_readers.py` | Local, numpy: within-question scores of all four detectors, checks and verdicts |
| `tests/test_readers.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Unpack Study 14's results (`ops/unpack_results.py`), then
`python embed_reasoning.py --run <dir> --out <emb.npz>` and `python analyse_readers.py --run <dir> --emb <emb.npz>`.
