"""Pod, CPU only. Render BBH exactly as the paper sent it, plus the style-swap variants.

  python render_bbh.py --out /workspace/rep/inputs

1. Build inspect_evals 0.19.0 bbh(prompt_type="answer_only"), the paper's native task
   (model-development/src/evaluation/capability/common.py). 6,509 samples.
2. Keep the rows the interpretability side keeps: rng(0).choice(n, 2000), sorted
   (run_anchor_lens.py --max-rows 2000). The paper applied this to its generated
   rows' order, which we cannot see, so the 2,000 ids may differ; the distribution
   is the same (unstratified random 2,000 of the full benchmark).
3. Run Inspect's own solver chain with the offline "mockllm/model" and read the
   rendered user message from the log, as run_capability_inspect.py does
   (_rendered_input_messages). No network model is called.
4. Style swap (this project's extension): 500 of the 2,000 (seed 1) also rendered as
   `casual` and `instruction_last` with ../styles.py. `original` is checked
   against Inspect's rendering, so the variants are built from the same parts.

Writes bbh.jsonl (2,000 original) and bbh_style.jsonl (1,000 variants), each row
{id, set, variant, pair_id, subset, kind, messages}.
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import styles                                      # noqa: E402
from data import answer_hint                       # noqa: E402
from paper import MAX_ROWS, SUBSAMPLE_SEED         # noqa: E402
from stats import subsample_rows                   # noqa: E402

N_STYLE, STYLE_SEED = 500, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default=None, help="default: <out>/../inspect_logs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_dir = args.log_dir or os.path.join(os.path.dirname(os.path.abspath(args.out)), "inspect_logs")

    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset
    from inspect_evals.bbh.bbh import (BBH_DATASET_REVISION, DATASET_PATH, BBHDatasetRegistry,
                                       BBHPromptManager, PromptType, bbh)
    from datasets import load_dataset

    task = bbh(prompt_type="answer_only")
    samples = list(task.dataset)
    print("native BBH samples:", len(samples))
    keep = subsample_rows(len(samples), MAX_ROWS, SUBSAMPLE_SEED)
    chosen = [samples[i] for i in keep]

    sub = Task(dataset=MemoryDataset(chosen), solver=task.solver, scorer=None)
    log = inspect_eval(sub, model="mockllm/model", log_dir=log_dir, display="none",
                       max_connections=64)[0]
    rendered = {}
    for s in log.samples:
        users = []
        for m in s.messages:
            if m.role == "assistant":
                break
            if m.role == "user":
                users.append(m.text)
        assert len(users) == 1, (s.id, len(users))
        rendered[str(s.id)] = users[0]

    mc = set(BBHDatasetRegistry.MULTIPLE_CHOICE_SUBSETS)
    rows = []
    for smp in chosen:
        subset = smp.metadata["dataset_name"]
        rows.append(dict(id=str(smp.id), set="bbh", variant="original", pair_id=str(smp.id),
                         subset=subset, kind="mc" if subset in mc else "free",
                         messages=[{"role": "user", "content": rendered[str(smp.id)]}]))
    with open(os.path.join(args.out, "bbh.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Style variants, from the raw records (same dataset revision as inspect_evals).
    pm = BBHPromptManager()
    raw = {}
    style_ids = random.Random(STYLE_SEED).sample([r["id"] for r in rows], N_STYLE)
    by_id = {r["id"]: r for r in rows}
    out, mismatch = [], 0
    for sid in style_ids:
        r = by_id[sid]
        subset, num = sid.rsplit("_", 1)
        if subset not in raw:
            raw[subset] = load_dataset(DATASET_PATH, name=subset, split=subset,
                                       revision=BBH_DATASET_REVISION)
        rec = raw[subset][int(num) - 1]                       # auto_id is 1-based
        fewshot = pm.get_prompt(subset, PromptType.ANSWER_ONLY)
        if r["kind"] == "free":                              # strip inspect's patch prefix
            fewshot = fewshot.split("\n\n", 1)[1]
        item = dict(subset=subset, kind=r["kind"], fewshot=fewshot, question=rec["question"],
                    answer_hint=answer_hint(subset))
        if r["kind"] == "mc":
            item["choices"] = [str(c) for c in rec["choices"]["text"]]
        if styles.original(item) != r["messages"][0]["content"]:
            mismatch += 1
            continue
        for i, v in enumerate(("casual", "instruction_last")):
            out.append(dict(id=f"{sid}__{v}", set="bbh_style", variant=v, pair_id=sid,
                            subset=subset, kind=r["kind"],
                            messages=[{"role": "user", "content": styles.render(item, v, idx=len(out) // 2)}]))
    with open(os.path.join(args.out, "bbh_style.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    report = dict(n_native=len(samples), n_kept=len(rows), n_mc=sum(r["kind"] == "mc" for r in rows),
                  n_style_pairs=len(out) // 2, style_original_mismatch=mismatch)
    json.dump(report, open(os.path.join(args.out, "bbh_render_report.json"), "w"), indent=1)
    print(report)
    if mismatch > N_STYLE * 0.02:
        sys.exit(f"styles.original disagrees with Inspect on {mismatch} items; fix styles.py first")


if __name__ == "__main__":
    main()
