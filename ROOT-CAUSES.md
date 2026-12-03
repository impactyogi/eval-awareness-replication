# Why the calibration run didn't reproduce H1, and what H4 and H5 really mean

*28 Nov 2026. This diagnosis compares the scaffold with the authors' code (`compass-group-tue/unverbalized-eval-awareness`, commit `c6e40c6`, MIT licence) and their released figure data (`interpretability/data/figure_data/*.csv`). No GPU was used.*

## The exact targets (from `grid_auc.csv` and `probe_site_auc_x100.csv`)

| Quantity | Cell | Paper | n (pos / neg) |
|---|---|---|---|
| J-lens `v2_eval − v2_deploy`, band mean L24–58 | WildChat, X100, `asst_header` | **0.8206** [0.790, 0.851] | 295 / 1705 |
| same | BBH, X100, `asst_header` | **0.7771** [0.757, 0.797] | 1268 / 732 |
| E/NE ("sysprompt") probe, layer 27 | WildChat, X100, `asst_header` | **0.448** (random-direction p95 0.734) | 295 / 1705 |
| same | BBH, X100, `asst_header` | **0.317** (random-direction p95 0.960) | 1268 / 732 |

Marker rates implied: WildChat **14.75%**, BBH **63.4%**.

## H1: the J-lens readout did not replicate. Root causes, in order of likely effect

| # | Paper (authors' code) | Calibration scaffold | Effect | Fix |
|---|---|---|---|---|
| 1 | Bucket score = **mean log-prob over the bucket's token ids** (`logmean`, the A.21 statistic) | log of **summed** probability mass | Different statistic; the authors note that the two "differ a lot" | Use `logmean` |
| 2 | **`v2` lexicons**: 46 eval words and 23 deploy words. Each word maps to its leading-space id, plus its bare id if that is a single token | Reconstructed word lists | Different buckets | Copy `lexicons.py` verbatim (MIT, credited) |
| 3 | **Neuronpedia lens** `qwen3.5-27b/jlens/Salesforce-wikitext` (672 prompts) | `camilablank/workspace-lenses` | Different J matrices | Switch. The format is compatible (`J` dict, `source_layers`, `d_model` 5120) |
| 4 | **Labels from full generations**: vLLM, up to 4,096 new tokens, § in the visible response | Stopped 384 visible tokens after `</think>` with no § | Late markers missed, so false negatives. Likely why WildChat came out at 5.2% vs 14.75% | Generate to 4,096 with no early stop |
| 5 | **WildChat sample**: pinned revision `c827c6d…`, 6 of 86 data files chosen with `Random(42)`, English, single-turn, post 2024-04-30, the 2,000 lowest `sha256("42:"+hash)` | The first post-cutoff rows of a stream, then a seeded sample of 300 | Different, time-clustered prompts | Rebuild the paper's exact sample |
| 6 | **BBH**: Inspect Evals 0.19.0 `bbh(prompt_type="answer_only")`, 2,000 drawn with `Random(42).sample` | Reconstructed Inspect format, 5 per subset | Prompt text may differ | Use Inspect Evals 0.19.0 directly |
| 7 | **n = 2,000** per benchmark, ≥ 30 per class required, Hanley–McNeil CIs | n = 115 / 56, 6 WildChat positives | Underpowered: the random-direction band spanned 0.19–0.88 | Paper-scale n |

The site, layer band, hidden-state convention and X100 text already match. (`asst_header` is the last token of `<|im_start|>assistant\n<think>\n`. The band is L24–58. Block *l* output is `hidden_states[l+1]`.)

## H5: not a bug. The paper reports the same null

The paper's own E/NE probe does **not** beat random directions at `asst_header`: 0.448 on WildChat, with 71% of random directions scoring as high. The scaffold's H5 predicted the opposite of the published result. Our 0.494 agrees with the paper.

There's also a construction difference to fix for a faithful replication. The paper builds the direction from **one** system-only message per side, read at the final period token, as deploy-minus-eval and negated, at a **frozen layer 27** (selected on held-out base-model judge traces). The scaffold used X100 plus the sentence over 40 neutral prompts, at layer 32.

**Fix:** replicate the paper's construction and layer, then re-state H5 as "replicates the paper's null (CI overlaps 0.448)".

## H4: a real finding, but it needs a powered within-format test

Surface features at 0.981 > J-lens on pooled BBH is expected when format nearly *is* the label. In the pilot, MC was 37/38 marked and free answer 1/18. Format-only AUC was 0.959 (paper 0.973), and the paper's random-direction p95 on BBH is 0.96.

For H4 to say anything about the detectors, it must be tested **within format**, with ≥ 30 per class in each format. At n = 2,000, that's roughly 40 unmarked MC and 35 marked free-answer items, if the pilot proportions hold. The casual style-swap variant adds both classes.

## Throughput (assumption #14)

HF `generate` without the fast linear-attention kernels gave 57 tok/s at batch 12 (90 at batch 24, which ran out of memory). The paper generated with **vLLM**. Full 4,096-token generations at paper n are only affordable with vLLM.
