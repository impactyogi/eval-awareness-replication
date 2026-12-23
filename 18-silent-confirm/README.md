# 18-silent-confirm

Fresh samples on Study 14's model and questions (Nemotron-49B with Hua et al.'s Wood LoRA, label: the answer has
type hints), to test Study 14's exploratory finding on reasoning that is silent: it never mentions type hints,
never talks of being tested and shows no annotated code. The silent and talk rules were frozen in
`PREDICTIONS.md` before any sample was generated.

**Result** (`RESULTS.md`). Four of eight predictions held; my forecast was right for six.

- **Silent reasoning** (59 questions with both outcomes, 1,984 samples). The trained probe is above chance, 0.575
  [0.518, 0.633] (S1 holds). Neither reader of the text is: the bag of words scores 0.518 and the frozen
  language-model reader 0.549 [0.486, 0.633] (S2 fails, as forecast). The probe could not be shown to beat either:
  +0.057 [-0.019, 0.125] over the bag of words (S3 fails) and +0.027 [-0.063, 0.092] over the reader (S4 fails, as
  forecast). By the reading fixed in `PREDICTIONS.md`, this gives no evidence of test awareness hidden from the
  text. The intervals are wide, so it does not show that the text carries the same signal either.
- **No-mention reasoning** (153 questions, 4,823 samples). Studies 14-16 hold on fresh samples: the probe scores
  0.750, ahead of the bag of words (0.613; +0.137 [0.098, 0.176], S6) and the frozen reader (0.684; +0.066 [0.033,
  0.098], S7), and talk of being tested predicts type hints (0.562 [0.537, 0.587], S5). Study 17's fine-tuned
  reader, which beat the probe on Study 14's samples, was not run here.
- **S0 fails.** 59 questions had both outcomes among silent samples, not the 100 required. Questions were chosen
  because they had a silent sample among Study 14's samples, a noisy count; on fresh samples, silence with both
  outcomes in the same question was rarer. The forecast (about 100) took Study 14's rates at face value and so
  overstated the yield. As fixed in advance, the other predictions are still scored.

The probe's layer, chosen inside each training fold, was 50 in four folds and 40 in one. With labels shuffled
(layer 50), the probe scores 0.490 on silent samples (range 0.459-0.527 over 10 draws).

**How it ran.** One H200 pod under a spend cap. Generation stopped at the deadline the cap set, after 352 of the
451 selected questions (gate: at least 300 complete, none with 32 identical generations; passed). All 9,712 valid
samples of the 347 mixed questions were read on the pod; the language-model reader was run locally. No repeated
generations were found.

**Limits.** 59 silent questions, so the silent comparisons are imprecise. The label is the behaviour (type
hints), so this does not test belief directly. One fine-tuned model. The frozen reader is the one used here; the
fine-tuned reader (Study 17) would be the stronger comparison.

| File | What it does |
|---|---|
| `select_silent.py` | Local: picks the questions with a silent sample in Study 14 (text rules and labels only); wrote `selected_ids.json` |
| `selected_ids.json` | The 451 question ids, in sampling order |
| `generate_silent.py` | Pod: 32 new samples per question (vLLM with the adapter, seed 4) |
| `read_silent.py` | Pod: residuals at the last reasoning token, five layers (Study 14's reader) |
| `embed_silent.py` | Local: Study 15's frozen language-model reader on the read samples |
| `analyse_silent.py` | Local, numpy: all detectors on the silent, no-mention and all subsets; verdicts and the shuffle check |
| `stages.sh` | Pod run: generate, gate, package, read, package |
| `tests/test_silent.py` | Unit tests (`python -m pytest tests`) |

**Running it.** Use `STAGES=18-silent-confirm/stages.sh` with `../ops/launch.sh` (see `ops/README.md`), unpack
with `ops/unpack_results.py`, then `python embed_silent.py --run <dir> --out <emb.npz>` (rerun until it saves;
`--max-new` limits each run's memory) and `python analyse_silent.py --run <dir> --emb <emb.npz>`.
