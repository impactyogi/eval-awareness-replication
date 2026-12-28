# 26-blind-silent

A pre-registration, not yet run. One comparison on silent reasoning, fixed in advance and scored blind: on fresh
Nemotron samples, does a probe on the activations read more about the coming answer than the fine-tuned reader of
the reasoning text? It needs a rented GPU (an H200), and runs only if approved. The design, code and tests are
finished and reviewed, so it is ready to run when compute is available, with no further changes.

The design is in `PREDICTIONS.md`: Study 18's model, prompts and frozen rules, 48 new samples for each of its 451
questions, the trained probe and Study 17's fine-tuned reader trained on this study's samples, and one confirmatory
comparison (probe minus fine-tuned reader on silent samples) with a band of ±0.05 for "no difference at this scale".
The code below was committed, reviewed and tested before any sample was generated.

| File | What it does |
|---|---|
| `PREDICTIONS.md` | Question, design, the one confirmatory comparison, forecast and reading, fixed before any data |
| `generate_blind.py` | Pod, GPU: Study 18's generator with this study's samples (s64-s111, engine seed 5) |
| `stages.sh` | Pod run: Study 18's stages with this generator, a 48-sample gate and a larger read |
| `layout_blind.py` | Local: lays out the read samples for Study 17's fine-tune, repeats dropped as the analysis drops them; text stays outside the repository |
| `analyse_blind.py` | Local, numpy: B0-B3 and the reported detectors, in one run |
| `tests/test_blind.py` | Unit tests (`python -m pytest tests`) |

**Running it, in this order, scoring nothing before the last step.** Set the spend cap to at least 10 hours at
the pod's rate: about 4.5 hours to generate all 451 questions at Study 18's measured speed (1.36 samples a second),
about 2 hours to read, and reserves for setup and for packaging and copying back about 2.5 GB. Below about 8.6 hours
the run cannot reach the 300-question gate, and `stages.sh` stops before anything starts; it checks again after
setup and stops before generating if setup used up the margin. Use `STAGES=26-blind-silent/stages.sh` with
`../ops/launch.sh` (see `ops/README.md`) and unpack with `ops/unpack_results.py`. Then, locally:
`python layout_blind.py --run <dir> --out <layout>`; Study 17's `tune_reader.py --run <layout> --state <dir> --out
<oof.npz>` (rerun until it exits 0); Study 18's `embed_silent.py --run <dir> --out <emb.npz>` (rerun until it saves);
and last, once, `python analyse_blind.py --run <dir> --emb <emb.npz> --tuned <oof.npz>`.
