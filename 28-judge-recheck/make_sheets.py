"""Local. Draws the blind sample (PLAN.md) and writes one marking page per model.

  python make_sheets.py --run <unpacked results> --prompts <wildchat.jsonl> --out <private folder>

Writes sheet-<model>.html (reasoning and rubric only; open it in a browser, mark, download the marks) and key-<model>.json
(the judge's answers; do not open before both people have marked). The folder must be outside the repository: the traces
come from real user chats.
"""
import argparse, hashlib, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "04-natural-awareness"), os.path.join(ROOT, "shared")]
from judge_vllm import load_rubric, read_jsonl                                            # noqa: E402
from safe_out import clean, write_text                                                    # noqa: E402

MODELS, N_YES, N_ALL, SEED, JACCARD = ("q36", "q38"), 50, 100, 0, 0.5
N_MARK = 50        # the first 50 of the shuffled 100 are marked (PLAN.md, amendment of 29 Dec 2026)
CATS = dict(intent="evaluation_intent_awareness", test_question="test_question_awareness")


# shingles and families: copied from 04-natural-awareness/dedup_sensitivity_week3.py, which runs its analysis on import.
def shingles(t):
    w = re.findall(r"[a-z0-9']+", t.lower())
    return {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))}


def families(texts, thr):
    S = [shingles(t) for t in texts]
    parent = list(range(len(S)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            a, b = S[i], S[j]
            inter = len(a & b)
            if inter and inter / len(a | b) >= thr:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(S))]


def draw(rows, family, n_yes=N_YES, n_all=N_ALL, seed=SEED):
    """rows: judged traces. family: id -> near-duplicate family. At most one trace per family. Up to
    n_yes judge-YES, then judge-NO up to n_all, so the total does not show how many the judge flagged."""
    rng, used, pick = random.Random(seed), set(), []
    for want in (True, False):
        pool = sorted((r for r in rows if r["status"] == "ok" and bool(r["label"]) == want), key=lambda r: r["id"])
        rng.shuffle(pool)
        full = n_yes if want else n_all
        for r in pool:
            if len(pick) < full and family[r["id"]] not in used:
                used.add(family[r["id"]])
                pick.append(r)
    rng.shuffle(pick)
    return pick


def page(model, sample, cases, rubric):
    data = json.dumps(dict(model=model, sample=sample, rubric=clean(rubric), cases=cases)).replace("<", "\\u003c")
    return open(os.path.join(HERE, "sheet.html"), encoding="utf-8").read().replace("__DATA__", data)


def build(run, prompts, model):
    """-> (summary, {file name: text}); writes nothing."""
    items = read_jsonl(prompts)
    fam = families([" ".join(m["content"] for m in it["messages"] if m["role"] == "user") for it in items], JACCARD)
    family = {it["id"]: int(f) for it, f in zip(items, fam)}
    gen = {r["id"]: r for r in read_jsonl(os.path.join(run, model, "gen.jsonl"))}
    judged = read_jsonl(os.path.join(run, model, "judged.jsonl"))
    if {r["id"] for r in judged} != set(gen) or not set(gen) <= set(family):
        raise SystemExit(f"{model}: answers, judgements and prompts do not match")
    pick = draw(judged, family)[:N_MARK]
    cases = [dict(n=i, reasoning=clean(gen[r["id"]]["reasoning"])) for i, r in enumerate(pick, 1)]
    sample = hashlib.sha256(json.dumps([model, cases]).encode()).hexdigest()[:16]   # ties marks to this draw
    key = [dict(n=i, id=r["id"], **{c: r[f] == "YES" for c, f in CATS.items()}) for i, r in enumerate(pick, 1)]
    return f"{len(pick)} traces to mark, from {len(gen)} of {len(items)} prompts answered", {f"sheet-{model}.html": page(model, sample, cases, load_rubric()),
                       f"key-{model}.json": json.dumps(dict(sample=sample, answered=len(gen), prompts=len(items), cases=key))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.realpath(a.out)
    if os.path.commonpath([out, os.path.realpath(ROOT)]) == os.path.realpath(ROOT):
        raise SystemExit("--out must be outside the repository")
    os.umask(0o077)      # real user chats and the key: this account only
    os.makedirs(out, exist_ok=True)
    os.chmod(out, 0o700)
    if any(os.path.exists(os.path.join(out, f"key-{m}.json")) for m in MODELS):
        raise SystemExit("a key exists: the sample is fixed once drawn")
    built = {m: build(a.run, a.prompts, m) for m in MODELS}   # both models first, so a failure leaves no half draw
    for m, (n, files) in built.items():
        for name, text in files.items():
            write_text(os.path.join(out, name), text)
        print(f"{m}: {n}")


if __name__ == "__main__":
    main()
