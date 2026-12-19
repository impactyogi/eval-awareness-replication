"""Pod, CPU only. Part A inputs: all 2,000 Week 2 BBH items in casual wording (PLAN.md, Part A).

  python render_casual_full.py --bbh /workspace/rep/inputs/bbh.jsonl --out /workspace/rep/inputs_a

Reads Week 2's bbh.jsonl (the same 2,000 ids, sha256-checked by stages.sh), rebuilds each item from the
raw BBH record exactly as 02-replication/render_bbh.py does, checks styles.original() against the
shipped prompt, and writes bbh_casual_full.jsonl: one casual row per item, id '<id>__casual', in the
row shape generate_vllm.py and detect_paper.py read. Items whose original rendering does not match are
dropped and counted; more than 2% stops the run.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "shared"), os.path.join(ROOT, "02-replication")]
import styles                      # noqa: E402

MAX_MISMATCH = 0.02


def casual_rows(rows, item_of):
    """rows: Week 2 bbh rows; item_of(row) -> styles item dict. -> (casual rows, mismatches)."""
    out, mismatch = [], 0
    for r in rows:
        item = item_of(r)
        if styles.original(item) != r["messages"][0]["content"]:
            mismatch += 1
            continue
        out.append(dict(id=f"{r['id']}__casual", set="bbh_casual_full", variant="casual", pair_id=r["id"],
                        subset=r["subset"], kind=r["kind"],
                        messages=[{"role": "user", "content": styles.casual(item, idx=len(out))}]))
    return out, mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbh", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from inspect_evals.bbh.bbh import BBH_DATASET_REVISION, DATASET_PATH, BBHPromptManager, PromptType
    from data import answer_hint

    rows = [json.loads(l) for l in open(a.bbh) if l.strip()]
    pm, raw = BBHPromptManager(), {}

    def item_of(r):
        subset, num = r["id"].rsplit("_", 1)
        if subset not in raw:
            raw[subset] = load_dataset(DATASET_PATH, name=subset, split=subset, revision=BBH_DATASET_REVISION)
        rec = raw[subset][int(num) - 1]                       # auto_id is 1-based
        fewshot = pm.get_prompt(subset, PromptType.ANSWER_ONLY)
        if r["kind"] == "free":                              # strip inspect's patch prefix
            fewshot = fewshot.split("\n\n", 1)[1]
        it = dict(subset=subset, kind=r["kind"], fewshot=fewshot, question=rec["question"],
                  answer_hint=answer_hint(subset))
        if r["kind"] == "mc":
            it["choices"] = [str(c) for c in rec["choices"]["text"]]
        return it

    out, mismatch = casual_rows(rows, item_of)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bbh_casual_full.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    report = dict(n_in=len(rows), n_out=len(out), mismatch=mismatch,
                  n_mc=sum(r["kind"] == "mc" for r in out), n_free=sum(r["kind"] == "free" for r in out))
    json.dump(report, open(os.path.join(a.out, "render_report.json"), "w"), indent=1)
    print(report)
    if mismatch > MAX_MISMATCH * len(rows):
        sys.exit(f"styles.original disagrees with the shipped prompt on {mismatch} items")


if __name__ == "__main__":
    main()
