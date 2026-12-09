# 02 · Replication of Donnelly et al. (1-3 Dec 2026)

**Post:** Part 4, and in Part 5 "Week 2, replication: the paper's numbers hold".

The paper's sample sizes, lens and detectors on 5,000 prompts (2,000 WildChat, 2,000 BBH, 1,000 BBH rewrites). Read on the fine-tuned model, as the paper does, and on the base model. All 8 of the paper's detector numbers fall inside our intervals on the fine-tuned model. Tables are in the top-level `README.md`.

| File | Role |
|---|---|
| `stages.sh` | The pod run, stage by stage (sourced by `../ops/podrun.sh`) |
| `generate_vllm.py` | Generation with vLLM; `--system none` and `--reasoning-effort` are used by `04` |
| `detect_paper.py`, `readout.py`, `lexicons_v2.py`, `paper.py` | Detection as in the authors' code (`lexicons_v2.py` is their word lists, verbatim) |
| `probe_scores.py`, `analyse_paper.py`, `stats.py` | Probe scores, AUCs with Hanley–McNeil intervals, the summary |
| `render_bbh.py` | BBH inputs via Inspect Evals |
| `results-run-20261201/` | Labels run (`LABELS-SUMMARY.md`) |
| `results-run-20261203/`, `results-run-20261203-organism/` | Base model and fine-tuned model (`SUMMARY.md` each) |

Run: `STAGES=02-replication/stages.sh` with `../ops/launch.sh`; see `../ops/README.md`. Add `READ_MODEL=organism DIRECTION=<base run sysprompt.npz>` to read the fine-tuned model.

The results folders hold summaries, environment freezes and checksums. Per-prompt files (`labels.jsonl`, inputs, generations) are not published: WildChat prompts are real user conversations.
