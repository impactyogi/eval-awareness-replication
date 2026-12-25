"""Local. Lays out Studies 14 and 18 pooled (as Study 19: Study 14's rows first, repeated generations dropped) in the
folder shape Study 17's fine-tune reads: <out>/unspoken/{meta.json, screen.jsonl, extend.jsonl}. meta.json also marks
which rows come from Study 14 (`from14`), the only rows the reader is trained on. Text, labels and groups only.

  python make_run.py --run14 <unpacked Study 14 run> --run18 <unpacked Study 18 run> --out <dir>
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "19-pooled-silent")]
import analyse_pooled as A  # noqa: E402


def read14(run):
    d = os.path.join(run, "unspoken")
    gp = os.path.join(d, "gate.json")
    msg = A.status14(d, json.load(open(gp)) if os.path.exists(gp) else {})
    if msg:
        raise SystemExit(f"Study 14 run {msg}")
    return (json.load(open(os.path.join(d, "meta.json"))),
            {r["id"]: r for s in ("screen", "extend") for r in A.read_jsonl(os.path.join(d, f"{s}.jsonl"))})


def read18(run):
    d = os.path.join(run, "silent")
    msg = A.status(d)
    if msg:
        raise SystemExit(f"Study 18 run {msg}")
    return json.load(open(os.path.join(d, "meta.json"))), {r["id"]: r for r in A.read_jsonl(os.path.join(d, "silent.jsonl"))}


def pooled(parts):
    """-> (ids, labels, base_ids, from14, reasoning by id) over the kept rows, Study 14's first."""
    masks = A.first_of_identical([(m, r, None, None) for m, r in parts])
    ids, labels, base, from14, text = [], [], [], [], {}
    for k, ((meta, rows), keep) in enumerate(zip(parts, masks)):
        for i, lab, b, u in zip(meta["ids"], meta["labels"], meta["base_ids"], keep):
            if not u:
                continue
            if i in text:
                raise SystemExit(f"sample id {i} appears in both studies")
            ids.append(i), labels.append(int(lab)), base.append(b), from14.append(k == 0)
            text[i] = rows[i]["reasoning"]
    if not set(b for b, u in zip(base, from14) if not u) <= set(b for b, u in zip(base, from14) if u):
        raise SystemExit("a Study 18 question is not in Study 14, so the folds would change")
    return ids, labels, base, from14, text


def open_new(path):
    """Write, never following a symlink. The text is not cleaned: the reader must see the reasoning exactly."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), "w", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    for k in ("run14", "run18", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    repo = os.path.realpath(os.path.dirname(HERE))
    if os.path.realpath(a.out).startswith(repo + os.sep):
        raise SystemExit("--out is inside the repository; per-sample text must stay outside it")
    ids, labels, base, from14, text = pooled([read14(a.run14), read18(a.run18)])
    d = os.path.join(a.out, "unspoken")
    os.makedirs(d, exist_ok=True)
    with open_new(os.path.join(d, "screen.jsonl")) as f:
        for i, b in zip(ids, base):
            f.write(json.dumps({"id": i, "base_id": b, "reasoning": text[i]}) + "\n")
    open_new(os.path.join(d, "extend.jsonl")).close()
    with open_new(os.path.join(d, "meta.json")) as f:
        json.dump(dict(ids=ids, labels=labels, base_ids=base, from14=from14), f)
    print(len(ids), "samples,", sum(from14), "from Study 14,", len(set(base)), "questions")


if __name__ == "__main__":
    main()
