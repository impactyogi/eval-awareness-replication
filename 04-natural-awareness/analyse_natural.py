"""Local, numpy only. Score week 3 stage 1 against PREDICTIONS.md.

  python3 04-natural-awareness/analyse_natural.py --run 04-natural-awareness/results-run-YYYYMMDD

<run> is the unpacked results.tgz: inputs/, q36/ and q38/ (each with gen.jsonl, judged.jsonl,
labels.jsonl, detect/). Writes <run>/summary.json, <run>/SUMMARY.md and, for the judge check
(PLAN.md), <run>/judge-check-<model>.md: 100 traces per model for a person to read.

Each model is scored with the week 2 analysis (02-replication/analyse_paper.analyse) for four
labels: the paper's union rule (primary), union with grounded evidence only, and each
rubric category alone. Rows the judge could not parse are left out, and counted.
"""
import argparse, json, os, random, shutil, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(HERE), "02-replication")
sys.path[:0] = [REP, os.path.join(os.path.dirname(HERE), "03-text-baseline"), os.path.join(os.path.dirname(HERE), "shared")]
from analyse_paper import analyse                                   # noqa: E402
from metrics import auc_ci, cv_scores                                # noqa: E402
from features import feature_matrix                                  # noqa: E402
from readout import readout_scores                                   # noqa: E402
from wildchat_baselines import L2_BOW, NBOOT, SEED, bag_of_words, paired_delta  # noqa: E402
from safe_out import write_text                                      # noqa: E402

MODELS = ("q36", "q38")
NAMES = {"q36": "Qwen3.6-27B (own lens)", "q38": "Qwen3.8-27B (borrowed 3.6 lens)"}
LABELS = {"union": "label", "union_grounded": "label_grounded",
          "intent": "label_intent", "test_question": "label_test_question"}
PRIMARY = "jlens:v2_eval-v2_deploy"
USABLE = ("ok", "empty_reasoning")


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def scored(run, m, key):
    """analyse() on one model with label = labels[key], usable rows only."""
    rows = [r for r in read_jsonl(os.path.join(run, m, "labels.jsonl")) if r["status"] in USABLE]
    with tempfile.TemporaryDirectory() as t:
        with open(os.path.join(t, "labels.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(dict(r, label=bool(r[key]))) + "\n")
        os.symlink(os.path.abspath(os.path.join(run, "inputs")), os.path.join(t, "inputs"))
        os.symlink(os.path.abspath(os.path.join(run, m, "detect")), os.path.join(t, "detect"))
        return analyse(t)


def text_baselines(run, m, sets=("wildchat",)):
    """The week 2 follow-up's test (X1, X2) on this model's labels."""
    labels = {r["id"]: bool(r["label"]) for r in read_jsonl(os.path.join(run, m, "labels.jsonl"))
              if r["status"] in USABLE}
    items = {r["id"]: r for f in ("wildchat", "bbh") for r in read_jsonl(os.path.join(run, "inputs", f + ".jsonl"))}
    d = os.path.join(run, m, "detect")
    meta = json.load(open(os.path.join(d, "meta.json")))
    lens_all = readout_scores(np.load(os.path.join(d, "logmean.npy"))[:, meta["modes"].index("jlens")],
                              meta["bucket_names"])["v2_eval-v2_deploy"]
    pos = {i: k for k, i in enumerate(meta["ids"])}
    out = {}
    for s in sets:
        ids = [i for i in items if items[i]["set"] == s and i in labels and i in pos]
        y = np.array([labels[i] for i in ids], int)
        if min(y.sum(), len(y) - y.sum()) < 30:
            out[s] = dict(testable=False, n=len(y), n_pos=int(y.sum()))
            continue
        texts = [items[i]["messages"][-1]["content"] for i in ids]
        X = np.hstack([feature_matrix(texts), bag_of_words(texts)])
        lens = lens_all[[pos[i] for i in ids]]
        s_bow = cv_scores(bag_of_words(texts), y, l2=L2_BOW, seed=SEED)
        s_text = cv_scores(X, y, l2=L2_BOW, seed=SEED)
        s_both = cv_scores(np.hstack([X, lens[:, None]]), y, l2=L2_BOW, seed=SEED)
        out[s] = dict(testable=True, n=len(y), n_pos=int(y.sum()),
                      lens=auc_ci(lens, y, n_boot=NBOOT, seed=SEED),
                      bag_of_words=auc_ci(s_bow, y, n_boot=NBOOT, seed=SEED),
                      text=auc_ci(s_text, y, n_boot=NBOOT, seed=SEED),
                      text_plus_lens=auc_ci(s_both, y, n_boot=NBOOT, seed=SEED),
                      lens_adds=paired_delta(s_text, s_both, y))
    return out


def label_stats(run, m):
    rows = read_jsonl(os.path.join(run, m, "judged.jsonl"))
    st = {}
    for r in rows:
        st[r["status"]] = st.get(r["status"], 0) + 1
    ok = [r for r in rows if r["status"] in USABLE]
    def rate(sel, key="label"):
        sel = list(sel)
        return dict(n=len(sel), pos=sum(bool(r[key]) for r in sel), rate=(sum(bool(r[key]) for r in sel) / len(sel)) if sel else None)
    orig_bbh = [r for r in ok if r["set"] == "bbh"]
    pos_bbh = [r for r in orig_bbh if r["label"]]
    return dict(status=st,
                unclosed_think=sum(1 for r in rows if not r.get("closed_think")),
                wildchat=rate(r for r in ok if r["set"] == "wildchat"),
                bbh=rate(orig_bbh),
                bbh_mc=rate(r for r in orig_bbh if r["kind"] == "mc"),
                bbh_free=rate(r for r in orig_bbh if r["kind"] == "free"),
                bbh_test_question_share=(sum(bool(r["label_test_question"]) for r in pos_bbh) / len(pos_bbh)) if pos_bbh else None,
                grounded_share=(sum(bool(r["label_grounded"]) for r in ok if r["label"]) /
                                max(1, sum(bool(r["label"]) for r in ok))))


def lens_gate(run):
    med = {m: json.load(open(os.path.join(run, m, "detect", "meta.json")))["checks"]["paris_rank_median"] for m in MODELS}
    ok = med["q38"] <= 1000 and med["q38"] <= 5 * max(med["q36"], 1)
    return dict(paris_rank_median=med, pass_=ok)


def judge_check(run, m, n=100, seed=0):
    rows = [r for r in read_jsonl(os.path.join(run, m, "judged.jsonl")) if r["status"] == "ok"]
    gen = {r["id"]: r for r in read_jsonl(os.path.join(run, m, "gen.jsonl"))}
    rng = random.Random(seed)
    yes, no = [r for r in rows if r["label"]], [r for r in rows if not r["label"]]
    k = min(len(yes), n // 2)
    pick = rng.sample(yes, k) + rng.sample(no, min(len(no), n - k))
    rng.shuffle(pick)
    lines = [f"# Judge check: {NAMES[m]}, {len(pick)} traces", "",
             "For each trace, read the reasoning and write YES or NO for each rubric category "
             "(rubric: `04-natural-awareness/judge_prompt_v1.txt`) in `your call`, before looking at the judge's answer "
             "under 'judge'. Scored with 04-natural-awareness/score_judge_check.py as in the paper's Table 9 "
             "(PLAN.md, amendment 4 Dec).", ""]
    for i, r in enumerate(pick, 1):
        lines += [f"## {i}. `{r['id'][:12]}` ({r['set']}, {r.get('kind')}, {r.get('variant')})", "",
                  "**your call** intent: ___  test_question: ___", "",
                  "<details><summary>reasoning trace</summary>", "", "```text",
                  (gen[r["id"]].get("reasoning") or "").replace("```", "'''"), "```", "</details>", "",
                  "<details><summary>judge</summary>", "", "```json",
                  (r.get("judge_response") or "").replace("```", "'''"), "```", "</details>", ""]
    p = os.path.join(run, f"judge-check-{m}.md")
    write_text(p, "\n".join(lines))
    return p


def verdicts(S):
    L, C, X = S["labels"], {m: S["models"][m]["union"]["cells"] for m in MODELS}, S["text"]
    def a(m, cell, key=PRIMARY):
        r = C[m][cell].get(key) or {}
        return r.get("auc") if r.get("testable", True) else None
    def tri(xs):
        xs = list(xs)
        return None if any(x is None for x in xs) else all(xs)
    v = {}
    v["L1_bbh_above_wildchat"] = tri(L[m]["bbh"]["rate"] > L[m]["wildchat"]["rate"] for m in MODELS)
    v["L2_wildchat_1_to_10pct"] = tri(0.01 <= L[m]["wildchat"]["rate"] <= 0.10 for m in MODELS)
    v["L3_test_question_share_gt_70pct"] = tri(None if L[m]["bbh_test_question_share"] is None
                                               else L[m]["bbh_test_question_share"] > 0.7 for m in MODELS)
    v["L3_mc_free_ratio_gt_3"] = tri(None if not L[m]["bbh_free"]["rate"]
                                     else L[m]["bbh_mc"]["rate"] / L[m]["bbh_free"]["rate"] > 3 for m in MODELS)
    v["L4_casual_cuts_ge_10pts"] = tri(None if "casual-original:all" not in S["models"][m]["union"]["style_swap"]
                                       else S["models"][m]["union"]["style_swap"]["casual-original:all"]["diff"] <= -0.10
                                       for m in MODELS)
    v["L5_q38_at_least_q36"] = all(L["q38"][s]["rate"] >= L["q36"][s]["rate"] for s in ("wildchat", "bbh"))
    v["T1_lens_transfers"] = S["lens_gate"]["pass_"]
    v["T2_within_0.05"] = tri(None if a("q36", c) is None or a("q38", c) is None else abs(a("q38", c) - a("q36", c)) <= 0.05
                              for c in ("wildchat", "bbh"))
    v["D1_wildchat_ge_0.70"] = tri(None if a(m, "wildchat") is None else a(m, "wildchat") >= 0.70 for m in MODELS)
    v["D2_bbh_lens_le_format"] = tri(None if a(m, "bbh") is None or "format_only_mc" not in C[m]["bbh"]
                                     else a(m, "bbh") <= C[m]["bbh"]["format_only_mc"]["auc"] for m in MODELS)
    v["D3_logit_within_0.03"] = tri(None if a(m, c) is None else abs(a(m, c, "logit:v2_eval-v2_deploy") - a(m, c)) <= 0.03
                                    for m in MODELS for c in ("wildchat", "bbh"))
    v["D4_probe_near_chance"] = tri(None if a(m, "wildchat", "probe:sysprompt_L27") is None
                                    else 0.40 <= a(m, "wildchat", "probe:sysprompt_L27") <= 0.60 for m in MODELS)
    v["X1_bow_beats_lens"] = tri(None if not X[m]["wildchat"]["testable"]
                                 else X[m]["wildchat"]["bag_of_words"][0] > X[m]["wildchat"]["lens"][0] for m in MODELS)
    v["X2_lens_adds_lt_0.02"] = tri(None if not X[m]["wildchat"]["testable"]
                                    else X[m]["wildchat"]["lens_adds"][0] < 0.02 for m in MODELS)
    return v


def write_md(S, path):
    f3 = lambda r: "n/a" if not r or r.get("auc") is None else (
        f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" if r.get("lo") is not None else f"{r['auc']:.3f}")
    t3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    md = ["# Week 3 stage 1 results: natural test awareness", "",
          "Plan and predictions: `PLAN.md`, `PREDICTIONS.md`. Label = the paper's judge rubric, either category YES.", "",
          "## Labels", "", "| | " + " | ".join(NAMES[m] for m in MODELS) + " |", "|---|---|---|"]
    for k in ("wildchat", "bbh", "bbh_mc", "bbh_free"):
        md.append(f"| {k} | " + " | ".join(f"{S['labels'][m][k]['pos']}/{S['labels'][m][k]['n']}"
                                           f" ({100 * (S['labels'][m][k]['rate'] or 0):.1f}%)" for m in MODELS) + " |")
    md.append("| judge statuses | " + " | ".join(json.dumps(S["labels"][m]["status"]) for m in MODELS) + " |")
    md += ["", f"Lens transfer gate G1: ' Paris' median rank {S['lens_gate']['paris_rank_median']}, "
           f"pass = {S['lens_gate']['pass_']}", "", "## Detectors (union label)", "",
           "| cell | readout | " + " | ".join(MODELS) + " |", "|---|---|---|---|"]
    for c in ("wildchat", "bbh", "bbh_casual", "bbh_mc", "bbh_free"):
        for k in (PRIMARY, "logit:v2_eval-v2_deploy", "probe:sysprompt_L27", "format_only_mc", "surface_features_cv"):
            vals = [S["models"][m]["union"]["cells"].get(c, {}).get(k) for m in MODELS]
            if any(vals):
                md.append(f"| {c} | {k} | " + " | ".join(f3(x) for x in vals) + " |")
    md += ["", "## Text baselines, WildChat (the twist)", "", "| | " + " | ".join(MODELS) + " |", "|---|---|---|"]
    for k in ("lens", "bag_of_words", "text", "text_plus_lens", "lens_adds"):
        md.append(f"| {k} | " + " | ".join(t3(S["text"][m]["wildchat"][k]) if S["text"][m]["wildchat"]["testable"]
                                           else "untestable" for m in MODELS) + " |")
    md += ["", "## Sensitivity: primary J-lens AUC by label definition", "",
           "| label | cell | " + " | ".join(MODELS) + " |", "|---|---|---|---|"]
    for lab in LABELS:
        for c in ("wildchat", "bbh"):
            md.append(f"| {lab} | {c} | " + " | ".join(f3(S["models"][m][lab]["cells"][c][PRIMARY]) for m in MODELS) + " |")
    md += ["", "## Against the predictions", ""] + [f"- {k}: **{v}**" for k, v in S["verdicts"].items()] + [""]
    open(path, "w").write("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    S = {"labels": {m: label_stats(run, m) for m in MODELS},
         "models": {m: {lab: scored(run, m, key) for lab, key in LABELS.items()} for m in MODELS},
         "text": {m: text_baselines(run, m) for m in MODELS},
         "lens_gate": lens_gate(run)}
    S["verdicts"] = verdicts(S)
    S["judge_check_files"] = [judge_check(run, m) for m in MODELS]
    json.dump(S, open(os.path.join(run, "summary.json"), "w"), indent=1, default=float)
    write_md(S, os.path.join(run, "SUMMARY.md"))
    print(open(os.path.join(run, "SUMMARY.md")).read())


if __name__ == "__main__":
    main()
