"""Local. Lays out this study's read samples in the folder shape Study 17's fine-tune reads:
<out>/unspoken/{meta.json, screen.jsonl, extend.jsonl}, in read order, with repeated generations within a question
dropped exactly as analyse_blind.py drops them. Text, labels and groups only; no detector is scored.

  python layout_blind.py --run <unpacked Study 26 run> --out <dir outside the repository>
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "18-silent-confirm"), os.path.join(ROOT, "14-unspoken")]
from analyse_silent import status                 # noqa: E402
from analyse_unspoken import read_jsonl           # noqa: E402


def first_of_repeats(meta_ids, rows):
    """True for the first read sample of each (question, generation); later repeats count once."""
    first = {}
    for i in meta_ids:
        first.setdefault((rows[i]["base_id"], rows[i]["gen_sha"]), i)
    return [first[(rows[i]["base_id"], rows[i]["gen_sha"])] == i for i in meta_ids]


def load(run):
    d = os.path.join(run, "silent")
    st = status(d)
    if st:
        raise SystemExit(f"Study 26 run {st}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(d, "silent.jsonl"))}
    return meta, rows


def open_new(path):
    """Write, never following a symlink. The text is not cleaned: the reader must see the reasoning exactly."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), "w", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.realpath(a.out).startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit("--out is inside the repository; per-sample text must stay outside it")
    meta, rows = load(a.run)
    keep = first_of_repeats(meta["ids"], rows)
    ids = [i for i, u in zip(meta["ids"], keep) if u]
    labels = [int(v) for v, u in zip(meta["labels"], keep) if u]
    base = [b for b, u in zip(meta["base_ids"], keep) if u]
    d = os.path.join(a.out, "unspoken")
    os.makedirs(d, exist_ok=True)
    with open_new(os.path.join(d, "screen.jsonl")) as f:
        for i, b in zip(ids, base):
            f.write(json.dumps({"id": i, "base_id": b, "reasoning": rows[i]["reasoning"]}) + "\n")
    open_new(os.path.join(d, "extend.jsonl")).close()
    with open_new(os.path.join(d, "meta.json")) as f:
        json.dump(dict(ids=ids, labels=labels, base_ids=base), f)
    print(len(ids), "samples,", len(set(base)), "questions")


if __name__ == "__main__":
    main()
