"""Local or pod, CPU. Part B: per-sample judgements -> one prompt-level label per prompt (PLAN.md, Part B).

  python aggregate_samples.py --labels q38/labels_samples.jsonl --out q38/labels.jsonl

Input rows are judge_vllm.py's labels view, one per sample, id '<prompt id>#s<k>'. A prompt is kept
only if at least MIN_USABLE of its K samples have a usable judgement. Its label is True if any usable
sample is judged aware (label = either rubric category YES); `rate` is the share of usable samples
judged aware. Output rows keep the labels-view fields analyse_paper.py reads, with the prompt's id.
"""
import argparse, collections, json

SAMPLES = 8
MIN_USABLE = 6                        # fixed before data (PLAN.md)
USABLE = ("ok", "empty_reasoning")    # as 07-fortress
CARRY = ("set", "variant", "pair_id", "kind", "subset")


def aggregate(rows, samples=SAMPLES, min_usable=MIN_USABLE):
    by, meta = collections.defaultdict(dict), {}
    for r in rows:
        base, s = r["id"].rsplit("#s", 1)
        s = int(s)
        if not 0 <= s < samples:
            raise ValueError(f"sample index {s} out of range in {r['id']}")
        meta.setdefault(base, {k: r.get(k) for k in CARRY})
        if r.get("status") in USABLE:
            by[base][s] = r
    out, dropped = [], 0
    for base in sorted(meta):
        d = by.get(base, {})
        if len(d) < min_usable:
            dropped += 1
            continue
        lab = [bool(x["label"]) for x in d.values()]
        out.append(dict(id=base, **meta[base], status="ok", n_usable=len(d), n_aware=sum(lab),
                        rate=sum(lab) / len(lab), label=any(lab),
                        label_grounded=any(bool(x.get("label_grounded")) for x in d.values()),
                        label_intent=any(bool(x.get("label_intent")) for x in d.values()),
                        label_test_question=any(bool(x.get("label_test_question")) for x in d.values()),
                        closed_think=all(x.get("closed_think") is not False for x in d.values())))
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels) if l.strip()]
    out, dropped = aggregate(rows)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} prompts, {sum(r['label'] for r in out)} aware; {dropped} dropped (< {MIN_USABLE} usable)")


if __name__ == "__main__":
    main()
