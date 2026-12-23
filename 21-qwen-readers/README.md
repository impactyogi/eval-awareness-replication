# 21-qwen-readers

Study 15's frozen reader and Study 17's fine-tuned reader of the reasoning, run on Study 10's Part A: Donnelly et
al.'s fine-tuned Qwen3.5-27B, each prompt answered 8 times, label the hidden marker. Does the fine-tuned reader's
win over the probe on Nemotron (Study 17) hold on this second model family? Run locally from data already collected;
the readers' code is Studies 15 and 17's, unchanged.

**Result** (`RESULTS.md`). Two of four predictions held; my forecast was right for three.

Within prompt (268 prompts with both outcomes, 2,144 samples):

- The frozen reader scores 0.577, level with the bag of words (0.563; +0.014 [-0.027, 0.057], Q1 fails, against my
  forecast).
- The trained probe (0.688) beats the frozen reader by 0.111 [0.067, 0.154] (Q2 holds).
- Fine-tuning raises the reader to 0.624, +0.047 [0.011, 0.085] over the frozen reader (Q3 holds).
- The probe beats the fine-tuned reader by 0.064 [0.025, 0.102] (Q4 fails, as forecast).

So on this model the probe stays ahead of every reader of the reasoning tried, including one fine-tuned on it. On
Nemotron (Study 17) the fine-tuned reader beat the probe. Two differences may explain it: here the reader trains on
about a sixth as many samples (about 1,700 per fold against about 10,900), and the marker is never written in the
reasoning, while on Nemotron the label (type hints) is a behaviour the reasoning often plans in words.

| File | What it does |
|---|---|
| `make_run.py` | Local: lays out Study 10's reasoning, labels and prompts in the folder shape Studies 15 and 17 read |
| `analyse_qwen.py` | Local, numpy: Study 10's probe and bag of words, both readers, within-prompt AUC, verdicts |

**Running it.** `python make_run.py --run <Study 10 run> --out <dir>`; then Study 15's `embed_reasoning.py --run <dir>`
and Study 17's `tune_reader.py --run <dir>` (rerun each until it saves); then `python analyse_qwen.py --run <Study 10
run> --emb <emb.npz> --tuned <oof.npz>`. About 1.5 hours on a laptop.

**Limits.** One seed; about 2,100 samples; one model. The reader settings were Study 17's, not tuned for this data.
