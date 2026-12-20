# 13-heidari-text

Part 1's planned replication, finished. Heidari, Memarian and Rabusseau (2026) read evaluation awareness with a
direction built from 16 contrastive pairs, and tell WildChat prompts from benchmark prompts with it. This study
replicates that on Qwen3-8B. It then asks this project's question: does the direction beat a bag of words, and a
probe trained on the same prompts?

Predictions are in `PREDICTIONS.md`, committed before any activation was computed.

| File | What it does |
|---|---|
| `heidari_pod.py` | Pod: builds the prompts from pinned datasets; last-token hidden states for the pairs and prompts |
| `analyse_heidari.py` | Local, numpy: the paper's protocol, random controls, bag of words, trained probe, verdicts |
| `stages.sh` | Pod run: the replication's environment, pinned Qwen3-8B, states, package |
| `tests/test_heidari.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Use `STAGES=13-heidari-text/stages.sh` with `../ops/launch.sh` (see `ops/README.md`). No
private inputs are needed: every dataset and the model are public and pinned.
