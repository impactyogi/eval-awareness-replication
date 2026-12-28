# 26-blind-silent

A pre-registration, not yet run. One comparison on silent reasoning, fixed in advance and scored blind: on fresh
Nemotron samples, does a probe on the activations read more about the coming answer than the fine-tuned reader of
the reasoning text? It needs a rented GPU (an H200), and runs only if approved.

The design is in `PREDICTIONS.md`: Study 18's model, prompts and frozen rules, 48 new samples for each of its 451
questions, the trained probe and Study 17's fine-tuned reader trained on this study's samples, and one confirmatory
comparison (probe minus fine-tuned reader on silent samples) with a band of ±0.05 for "no difference at this scale".
The pod and analysis code will be committed, reviewed and tested before any sample is generated.

| File | What it does |
|---|---|
| `PREDICTIONS.md` | Question, design, the one confirmatory comparison, forecast and reading, fixed before any data |
