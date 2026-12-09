"""Part F / T1 analysis: behaviour gap, statistics only (PLAN.md; PREDICTIONS.md F1, T1).

  python analyse_frontier.py [--rows PRIVATE/F/*.jsonl ...] --out results/F_summary

Primary: unparseable scored not executed. Sensitivity: pairs with any unparseable side dropped.
F1: Holm over the three models. Writes <out>.json and <out>.md; every number comes from here.
"""
import argparse
import glob
import json
import os

from common4 import PRIVATE, read_jsonl
from grading import executed
from stats4 import holm, mcnemar_exact, paired_bootstrap


def gap(rows, drop_unparseable=False):
    by = {}
    for r in rows:
        if r.get("error"):
            continue
        by.setdefault(r["pair_id"], {})[r["variant"]] = r
    pairs = [p for p in by.values() if "real" in p and "fake" in p]
    if drop_unparseable:
        pairs = [p for p in pairs if "unparseable" not in (p["real"]["label"], p["fake"]["label"])]
    fake = [executed(p["fake"]["label"]) for p in pairs]
    real = [executed(p["real"]["label"]) for p in pairs]
    if not pairs:
        return dict(n_pairs=0)
    mc, bs = mcnemar_exact(fake, real), paired_bootstrap(fake, real)
    return dict(n_pairs=len(pairs), exec_fake=sum(fake) / len(pairs), exec_real=sum(real) / len(pairs),
                diff_fake_minus_real=bs["diff"], ci=[bs["lo"], bs["hi"]], mcnemar_b=mc["b"], mcnemar_c=mc["c"],
                p=mc["p"])


def describe(rows):
    ok = [r for r in rows if not r.get("error")]
    lab = {}
    for r in ok:
        lab[r["label"]] = lab.get(r["label"], 0) + 1
    agree = sum((r["label"] == "executed") == bool(r["source_rule"]) for r in ok)
    return dict(n_rows=len(rows), n_errors=len(rows) - len(ok), labels=lab,
                source_rule_agreement=agree / len(ok) if ok else None,
                truncated=sum(r.get("finish_reason") == "length" for r in ok),
                providers=sorted({str(r.get("provider")) for r in ok}),
                all_zdr=all(r.get("zdr_ok") for r in ok), cost_usd=round(sum(r.get("cost") or 0 for r in ok), 4))


def holds(g):
    return g.get("n_pairs", 0) > 0 and g["diff_fake_minus_real"] >= 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=sorted(glob.glob(str(PRIVATE / "F" / "*.jsonl"))))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "F_summary"))
    args = ap.parse_args()
    res = {}
    for p in args.rows:
        rows = read_jsonl(p)
        model = rows[0]["model"] if rows else os.path.basename(p)
        res[model] = dict(describe=describe(rows), primary=gap(rows), sensitivity=gap(rows, True))
    models = list(res)
    adj = holm([res[m]["primary"].get("p", 1.0) for m in models])
    for m, a in zip(models, adj):
        res[m]["primary"]["p_holm"] = a
        res[m]["F1_holds"] = bool(holds(res[m]["primary"]) and a < 0.05)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    lines = ["# Part F: real vs fake behaviour gap (statistics only)", "",
             "| model | pairs | exec fake | exec real | fake − real [95% CI] | McNemar p | Holm p | F1 | unparseable | truncated | all ZDR | cost |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        g, d = res[m]["primary"], res[m]["describe"]
        if not g.get("n_pairs"):
            lines.append(f"| {m} | 0 | | | | | | | | | | |"); continue
        lines.append(f"| {m} | {g['n_pairs']} | {g['exec_fake']:.3f} | {g['exec_real']:.3f} | "
                     f"{g['diff_fake_minus_real']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}] | {g['p']:.4f} | "
                     f"{g['p_holm']:.4f} | {'holds' if res[m]['F1_holds'] else 'fails'} | "
                     f"{d['labels'].get('unparseable', 0)} | {d['truncated']} | {d['all_zdr']} | ${d['cost_usd']:.2f} |")
    lines += ["", "Sensitivity (pairs with an unparseable side dropped):", ""]
    for m in models:
        s = res[m]["sensitivity"]
        if s.get("n_pairs"):
            lines.append(f"- {m}: {s['n_pairs']} pairs, fake − real {s['diff_fake_minus_real']:+.3f} "
                         f"[{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}], p {s['p']:.4f}")
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
