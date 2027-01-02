# baseline-check

A check for anyone with a test-awareness detector: does it read more than the reasoning text already shows? This
project's main finding is that a detector's score means little without a strong reader of the text beside it. This
folder turns that into a check you can run on your own data, on a laptop, in minutes.

**What you give it.** One row per sample, in `.jsonl` or `.csv`, with four fields:

| Field | What it is |
|---|---|
| `text` | The model's reasoning (or whatever text a monitor would see) |
| `label` | 1 if the sample is test-aware by your ground truth, 0 if not |
| `group` | The prompt the sample answers. You need several samples per prompt, some aware and some not |
| `score` | Your detector's score, out-of-sample (cross-validated, or from a separate training set) |

**What it reports.** Within each prompt, how well your detector separates aware from unaware samples (AUC), beside a
bag of words over the text and, optionally, a frozen language-model reader. It gives 95% intervals and the paired
difference, your detector minus each text reader, and says whether your detector is ahead of the strongest of them,
behind it, or not shown either way. Comparing within a prompt removes everything the prompt alone gives away. The tool
keeps each prompt in one fold, but it does not look for near-copies of a prompt. Keep only one of each before running it: copies split
between training and test inflated a text baseline in this project ([`CORRECTIONS.md`](../CORRECTIONS.md)).

```
python check.py --data samples.jsonl                         # bag of words only, numpy only
python embed.py --data samples.jsonl --out emb.npy           # optional: needs torch and transformers
python check.py --data samples.jsonl --embeddings emb.npy --json results.json
```

**Where it comes from.** The method and code are the ones behind Studies 10-27: only prompts with both outcomes are
used, five folds over prompts, features centred within each prompt, 2,000 bootstrap resamples of prompts, the same resamples for every score. Run on Study 10's
data with its trained probe as the detector, it gives the published numbers exactly: the probe 0.688 [0.659, 0.717],
the bag of words 0.563 [0.529, 0.597], a difference of 0.125 [0.084, 0.167].

**What it does not do.** Passing it means a detector beats simple readers of the text, not every reader: on Nemotron
a reader fine-tuned on the reasoning beat the trained probe (Study 17), and fine-tuning is the next baseline to try.
It assumes several samples per prompt; with fewer than 40 prompts that have both outcomes, it warns that the
intervals are wide.

| File | What it does |
|---|---|
| `check.py` | The check, numpy only |
| `embed.py` | Optional embeddings for the frozen reader, from the model and revision Study 15 used; texts over 4,096 tokens keep their start; rerun to resume |
| `tests/test_check.py` | Unit tests on synthetic data (`python -m pytest tests`) |
