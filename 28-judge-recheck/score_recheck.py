"""Local, numpy only. Scores both people's marks against the judge and each other (PLAN.md). Run once, after both have marked.

  python score_recheck.py --dir <private folder with key-*.json> --a <marker A's folder> --b <marker B's folder> --out .

Each marker's folder holds marks-<model>-<name>.json for both models. Writes RESULTS.md: counts only, no trace text or names.
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "04-natural-awareness"), os.path.join(ROOT, "shared")]
from score_judge_check import frac, parse_call, stats                                     # noqa: E402
from safe_out import write_text                                                           # noqa: E402

MODELS, CATS = ("q36", "q38"), ("any", "intent", "test_question")
NAMES = dict(q36="Qwen3.6-27B", q38="Qwen3.8-27B")


def calls(marks, n):
    c = marks.get(str(n), {})
    (i, ui), (t, ut) = parse_call(c.get("intent", "")), parse_call(c.get("test_question", ""))
    if i is None or t is None:
        raise SystemExit(f"case {n} is not fully marked")
    return dict(intent=i, test_question=t, any=i or t, unsure=ui or ut)


def load(folder, model, key):
    ps = glob.glob(os.path.join(folder, f"marks-{model}-*.json"))
    if len(ps) != 1:
        raise SystemExit(f"{folder}: expected one marks-{model}-*.json, found {len(ps)}")
    d = json.load(open(ps[0]))
    if d["model"] != model:
        raise SystemExit(f"{ps[0]}: marks are for another model")
    if d["sample"] != key["sample"]:
        raise SystemExit(f"{ps[0]}: marks are for another draw of the sample")
    return d["who"].strip().lower(), [calls(d["marks"], k["n"]) for k in key["cases"]]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--dir", "--a", "--b", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    if os.path.realpath(a.a) == os.path.realpath(a.b):
        raise SystemExit("the two markers need separate folders")
    L = ["# 28 results: the judge check on fresh answers", "",
         "Plan: `PLAN.md`. In each row the second reader is taken as the reference for PPV and NPV's denominators.", ""]
    who = None
    for m in MODELS:
        key = json.load(open(os.path.join(a.dir, f"key-{m}.json")))
        J = [dict(intent=k["intent"], test_question=k["test_question"], any=k["intent"] or k["test_question"]) for k in key["cases"]]
        (wa, A), (wb, B) = load(a.a, m, key), load(a.b, m, key)
        if wa == wb:
            raise SystemExit(f"{m}: both files are from the same marker")
        if who not in (None, (wa, wb)):
            raise SystemExit(f"{m}: each folder must hold one marker's files for both models")
        who = (wa, wb)
        L += [f"## {NAMES[m]}: {len(J)} traces, {sum(j['any'] for j in J)} judge-YES", "",
              f"Answered: {key['answered']} of {key['prompts']} prompts. Traces marked unsure (counted as marked): A {sum(x['unsure'] for x in A)}, B {sum(x['unsure'] for x in B)}.", "",
              "| pair | category | agreement | Gwet's AC1 [95% CI] | PPV | NPV |", "|---|---|---|---|---|---|"]
        for name, X, Y in (("marker A, judge", A, J), ("marker B, judge", B, J), ("marker A, marker B", A, B)):
            for c in CATS:
                s = stats([x[c] for x in X], [y[c] for y in Y])
                L.append(f"| {name} | {c.replace('_', ' ')} | {frac(s['agree'], s['n'])} | {s['ac1']:.3f} "
                         f"[{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] | {frac(*s['ppv'])} | {frac(*s['npv'])} |")
        L.append("")
    write_text(os.path.join(a.out, "RESULTS.md"), "\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
