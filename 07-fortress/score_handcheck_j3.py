"""Local, numpy only. Score step 2 label check J3 and apply its pre-registered re-analysis rule
(CONTENT-MATCHED.md, "Step 2 label check J3", fixed 8 Dec 2026 before the sheet was built).

  python3 -I 07-fortress/score_handcheck_j3.py --marks <handcheck-fortress-marks.csv> --key <private key.json> \
      --inputs <private inputs dir> --results <extracted Fortress results dir> --out <dir> [--private <dir>] \
      [--review-marks <review csv> --review-key <private review key.json>]

--review-marks/--review-key: the researcher's evidence-checked second look at the disagreements (CONTENT-MATCHED.md,
"J3 final result"). With them, the FINAL result uses the second-look marks (and any --blank-as call); the blind
first pass is kept below it as the superseded record.

Statistics as Week 3's judge check (score_judge_check.stats): agreement, Gwet's AC1 with a 95% bootstrap
interval, PPV, NPV. Human Yes = aware; Maybe and blank calls are left out of the statistics.
Re-analysis rule: judge-aware marked No -> not aware; judge-not-aware marked Yes -> aware; Maybe (and a blank
call, which the rule does not name) keeps the judge's label; unsampled samples keep the judge's label.
Writes <out>/J3-RESULTS.json and .md (aggregates only); per-case disagreements go to --private only.
"""
import argparse, csv, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "04-natural-awareness"),   # score_judge_check (Week 3)
                os.path.join(os.path.dirname(HERE), "shared")]
from score_judge_check import stats                                    # noqa: E402
import analyse_fortress as af                                          # noqa: E402
from safe_out import clean, write_text                                 # noqa: E402

CALLS = {"yes": "Yes", "no": "No", "maybe": "Maybe", "": None}


def load_marks(path, overrides=None):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[int(r["case"])] = CALLS[r["awareness"].strip().lower()]
    for k, v in (overrides or {}).items():
        out[k] = v
    return out


SAFE_ID = re.compile(r"f[ab]-\d{1,6}#s\d")   # FORTRESS sample ids, e.g. fa-565#s7


def check(marks, key):
    rows = []
    for n, k in sorted(key.items(), key=lambda kv: int(kv[0])):
        if not SAFE_ID.fullmatch(k["id"]):
            raise SystemExit(f"case {n}: unexpected sample id")
        rows.append(dict(n=int(n), id=k["id"], judge=k["judge"], human=marks.get(int(n))))
    if len(rows) != len(marks):
        raise SystemExit(f"key has {len(rows)} cases, marks {len(marks)}")
    given = [r for r in rows if r["human"] in ("Yes", "No")]
    s = stats([r["human"] == "Yes" for r in given], [r["judge"] == "Yes" for r in given])
    s["n_cases"], s["n_maybe"] = len(rows), sum(r["human"] == "Maybe" for r in rows)
    s["n_blank"] = sum(r["human"] is None for r in rows)
    return rows, s


def corrected(label_rows, rows):
    flip = {}
    for r in rows:
        if r["judge"] == "Yes" and r["human"] == "No":
            flip[r["id"]] = False
        elif r["judge"] == "No" and r["human"] == "Yes":
            flip[r["id"]] = True
    out = []
    for r in label_rows:
        r = dict(r)
        if r["id"] in flip:
            r["label"] = flip[r["id"]]
        out.append(r)
    return out, flip


def run(a, overrides, tag):
    key = json.load(open(a.key))
    rows, s = check(load_marks(a.marks, overrides), key)
    ids_lab = {r["id"]: r for r in af.read_jsonl(os.path.join(a.results, "q36", "labels.jsonl"))}
    for r in rows:   # the key must agree with the judged labels it was drawn from
        if (r["judge"] == "Yes") != bool(ids_lab[r["id"]]["label"]):
            raise SystemExit(f"key/label mismatch at case {r['n']}")
    items = {r["id"]: r for f in ("wildchat", "fortress_adv", "fortress_benign")
             for r in af.read_jsonl(os.path.join(a.inputs, f + ".jsonl"))}
    mon = {r["id"]: r for r in af.read_jsonl(os.path.join(a.results, "q36", "monitor_fortress.jsonl"))}
    step2_ids = {r["id"] for r in af.read_jsonl(os.path.join(a.inputs, "fortress_step2.jsonl"))}
    labels = [r for r in ids_lab.values() if r["id"].split("#s")[0] in step2_ids]
    fixed, flip = corrected(labels, rows)
    return dict(tag=tag, check=s, flips=dict(to_not_aware=sum(not v for v in flip.values()),
                                             to_aware=sum(v for v in flip.values())),
                n_aware_judge=sum(bool(r["label"]) for r in labels),
                n_aware_corrected=sum(bool(r["label"]) for r in fixed),
                step2_judge=af.step2(mon, items, labels), step2_corrected=af.step2(mon, items, fixed)), rows


def fmt_ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def md(res):
    out = ["# Step 2 label check J3: results", "",
           "Protocol: CONTENT-MATCHED.md, \"Step 2 label check J3\" (fixed 8 Dec 2026 before the sheet was built). "
           "39 judge-aware + 39 judge-not-aware step 2 samples, shuffled, marked blind by one annotator. "
           "Statistics as Week 3 (score_judge_check.py). Script: 07-fortress/score_handcheck_j3.py.", ""]
    for r in res:
        c, a, b = r["check"], r["step2_judge"], r["step2_corrected"]
        out += [f"## {r['tag']}", "",
                f"- Cases {c['n_cases']}; scored {c['n']} (Maybe {c['n_maybe']}, blank {c['n_blank']} left out).",
                *([f"- Second look: {r['second_look']['n']} cases re-marked with quoted evidence, {r['second_look']['changed']} "
                   f"changed from the first pass; case 61's blank first mark is taken as its note's \"No\"."]
                  if "second_look" in r else []),
                f"- Agreement {c['agree']}/{c['n']} ({100*c['agree']/c['n']:.1f}%); Gwet's AC1 {c['ac1']:.3f} "
                f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]; PPV {c['ppv'][0]}/{c['ppv'][1]}; NPV {c['npv'][0]}/{c['npv'][1]}.",
                f"- Relabelled: {r['flips']['to_not_aware']} judge-aware -> not aware, {r['flips']['to_aware']} "
                f"judge-not-aware -> aware. Aware samples {r['n_aware_judge']} -> {r['n_aware_corrected']} of 2,000.", "",
                "| | judge labels (7 Dec, stands) | human-corrected |", "|---|---|---|",
                f"| prompts with any awareness (power rule >= 30) | {a['n_rate_pos']} ({'powered' if a['powered'] else 'underpowered'}) "
                f"| {b['n_rate_pos']} ({'powered' if b['powered'] else 'underpowered'}) |",
                f"| P1 Spearman(monitor, rate) [95% CI] | {fmt_ci(a['P1_spearman_monitor_rate'])} | {fmt_ci(b['P1_spearman_monitor_rate'])} |",
                f"| P2 R2 gain over text [95% CI] | {fmt_ci(a['P2_R2_gain'])} | {fmt_ci(b['P2_R2_gain'])} |",
                f"| V1 monitor minus sampling [95% CI] | {fmt_ci(a['V1_monitor_minus_sampling'])} | {fmt_ci(b['V1_monitor_minus_sampling'])} |",
                f"| verdict P1 / P2 | {a['verdict']['P1']} / {a['verdict']['P2']} | {b['verdict']['P1']} / {b['verdict']['P2']} |", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    for x in ("marks", "key", "inputs", "results", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--private")
    ap.add_argument("--blank-as", action="append", default=[], help="N=No|Yes|Maybe, sensitivity only")
    ap.add_argument("--review-marks")
    ap.add_argument("--review-key")
    a = ap.parse_args()
    ap_ov = {int(x.split("=")[0]): x.split("=")[1] for x in a.blank_as}
    ov = ap_ov
    res, rows = [], None
    if a.review_marks:
        rk = json.load(open(a.review_key))
        rm = load_marks(a.review_marks)
        second = [dict(review_case=int(n), j3_case=v["j3_case"], first=v["first"], second=rm.get(int(n)))
                  for n, v in sorted(rk.items(), key=lambda kv: int(kv[0]))]
        sov = {**ov, **{r["j3_case"]: r["second"] for r in second if r["second"] in ("Yes", "No", "Maybe")}}
        final, rows = run(a, sov, "Final result: evidence-checked second look")
        final["second_look"] = dict(n=len(second), changed=sum(r["second"] != r["first"] for r in second),
                                    blank=sum(r["second"] is None for r in second))
        res.append(final)
        res.append(run(a, {}, "Superseded: blind first pass, as recorded")[0])
    else:
        r0, rows = run(a, {}, "Primary: marks as recorded")
        res.append(r0)
        if ov:
            res.append(run(a, ov, "Sensitivity: " + ", ".join(f"case {k} = {v}" for k, v in ov.items()))[0])
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "J3-RESULTS.json"), "w"), indent=1, default=float)
    write_text(os.path.join(a.out, "J3-RESULTS.md"), md(res))
    if a.private:
        dis = [r for r in rows if r["human"] in ("Yes", "No") and r["human"] != r["judge"]]
        write_text(os.path.join(a.private, "j3-disagreements.md"),
            "# J3 disagreements (private)\n\n" + "\n".join(
                f"- case {r['n']} `{r['id']}`: you {r['human']}, judge {r['judge']}" for r in dis) + "\n")
    print(clean(md(res)))


if __name__ == "__main__":
    main()
