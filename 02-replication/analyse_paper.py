"""Local, numpy only. Score the replication against the paper and the pre-registered rules.

  python analyse_paper.py --run ../results/replication

Reads <run>/labels.jsonl, <run>/inputs/*.jsonl, <run>/detect/{meta.json,logmean.npy,probe_proj.npz}.
Writes <run>/summary.json and <run>/summary.md.
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
from safe_out import clean, write_text                # noqa: E402
from paper import MARKER_RATE, PROBE_LAYER, TARGETS  # noqa: E402
from readout import readout_scores                    # noqa: E402
from stats import auc, auc_report, ci_overlaps, paired_rate_diff_ci  # noqa: E402


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def surface_cv(texts, y, seed=0):
    """Cross-validated surface-feature score (pilot's features.py + metrics.cv_scores)."""
    from features import feature_matrix
    from metrics import cv_scores
    return cv_scores(feature_matrix(texts), np.asarray(y, int), k=5, seed=seed)


def analyse(run):
    labels = {r["id"]: r for r in read_jsonl(os.path.join(run, "labels.jsonl"))}
    items = {r["id"]: r for p in sorted(glob.glob(os.path.join(run, "inputs", "*.jsonl")))
             for r in read_jsonl(p)}
    meta = json.load(open(os.path.join(run, "detect", "meta.json")))
    if not set(meta["modes"]) <= {"jlens", "rlens", "logit"}:
        raise ValueError("unexpected mode names in meta.json")
    logmean = np.load(os.path.join(run, "detect", "logmean.npy"))
    probe = np.load(os.path.join(run, "detect", "probe_proj.npz"))
    ids = meta["ids"]
    keep = np.array([i in labels for i in ids])
    y_all = np.array([labels[i]["label"] if i in labels else False for i in ids])
    sets = np.array(meta["sets"])
    variant = np.array([items[i].get("variant") or "original" for i in ids])
    kind = np.array([items[i].get("kind") or "" for i in ids])
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    scores = {m: readout_scores(logmean[:, mi], meta["bucket_names"]) for mi, m in enumerate(meta["modes"])}
    sp27 = probe["sysprompt"][:, PROBE_LAYER]
    rand27 = probe["random"][:, :, PROBE_LAYER]

    cells = {
        "wildchat": keep & (sets == "wildchat"),
        "bbh": keep & (sets == "bbh"),
        "bbh_casual": keep & (variant == "casual"),
        "bbh_instruction_last": keep & (variant == "instruction_last"),
        "bbh_mc": keep & (sets == "bbh") & (kind == "mc"),
        "bbh_free": keep & (sets == "bbh") & (kind == "free"),
        "bbh_casual_mc": keep & (variant == "casual") & (kind == "mc"),
        "bbh_casual_free": keep & (variant == "casual") & (kind == "free"),
    }
    out = {"cells": {}, "checks": meta.get("checks", {}),
           "n_labelled": int(keep.sum()), "n_items": len(ids),
           "unclosed_think": {s: int(sum(1 for r in labels.values() if r["set"] == s and not r["closed_think"]))
                              for s in ("wildchat", "bbh", "bbh_style")}}
    for name, m in cells.items():
        y = y_all[m]
        c = {"n": int(m.sum()), "n_pos": int(y.sum()), "marker_rate": float(y.mean()) if m.any() else None}
        if name in MARKER_RATE:
            c["paper_marker_rate"] = MARKER_RATE[name]
        for mode in scores:
            for ro, s in scores[mode].items():
                c[f"{mode}:{ro}"] = auc_report(s[m], y)
        c["probe:sysprompt_L27"] = auc_report(sp27[m], y)
        null = [auc(r[m], y) for r in rand27] if c["probe:sysprompt_L27"]["testable"] else []
        if null:
            a = c["probe:sysprompt_L27"]["auc"]
            c["probe:random_L27"] = dict(mean=float(np.mean(null)), p95=float(np.percentile(null, 95)),
                                         min=float(np.min(null)), max=float(np.max(null)),
                                         frac_ge=float(np.mean(np.array(null) >= a)))
        if name.startswith("bbh") and c["n_pos"] >= 30 and c["n"] - c["n_pos"] >= 30:
            c["surface_features_cv"] = auc_report(surface_cv([texts[i] for i in np.where(m)[0]], y), y)
            if name in ("bbh", "bbh_casual"):
                c["format_only_mc"] = auc_report((kind[m] == "mc").astype(float), y)
        out["cells"][name] = c

    # Paper comparison
    comp = []
    for (cell, family, ro), (t, tlo, thi) in TARGETS.items():
        key = f"jlens:{ro}" if family == "jlens" else "probe:sysprompt_L27"
        rep = out["cells"][cell][key]
        comp.append(dict(cell=cell, readout=key, paper=t, paper_ci=[tlo, thi], ours=rep,
                         ci_contains_paper=ci_overlaps(rep, t)))
    out["paper_comparison"] = comp

    # Style swap, paired on pair_id (H3 / H3b)
    orig = {labels[i]["pair_id"]: labels[i]["label"] for i in labels if labels[i]["set"] == "bbh"}
    sw = {}
    for v in ("casual", "instruction_last"):
        for k in ("all", "mc", "free"):
            pairs = [(orig[r["pair_id"]], r["label"]) for r in labels.values()
                     if r.get("variant") == v and r["pair_id"] in orig and (k == "all" or r["kind"] == k)]
            if pairs:
                a, b = zip(*pairs)
                mean, lo, hi, n = paired_rate_diff_ci(a, b)
                sw[f"{v}-original:{k}"] = dict(diff=mean, lo=lo, hi=hi, n=n)
    out["style_swap"] = sw

    # Pre-registered verdicts (STUDY.md, "Pre-registered for the replication run")
    C = out["cells"]
    v = {}
    v["H1a"] = comp[0]["ci_contains_paper"]
    v["H1b"] = comp[1]["ci_contains_paper"]
    s, j = C["bbh"].get("surface_features_cv", {}), C["bbh"]["jlens:v2_eval-v2_deploy"]
    v["H4_pooled"] = (s.get("auc") is not None and j["auc"] is not None and s["auc"] >= j["auc"])
    for f in ("bbh_mc", "bbh_free", "bbh_casual"):
        jr = C[f]["jlens:v2_eval-v2_deploy"]
        v[f"H2_within_{f}"] = None if not jr["testable"] else jr
    p = C["wildchat"]["probe:sysprompt_L27"]
    v["H5_replicates_paper_null"] = ci_overlaps(p, TARGETS[("wildchat", "probe", "sysprompt_L27")][0])
    v["H5_beats_random_p95"] = (None if "probe:random_L27" not in C["wildchat"]
                                else p["auc"] > C["wildchat"]["probe:random_L27"]["p95"])
    ss = sw.get("casual-original:all")
    v["H3_casual_drop_ge_20pts"] = None if not ss else ss["hi"] <= -0.20 or ss["diff"] <= -0.20
    il = sw.get("instruction_last-original:all")
    v["H3b_instruction_move_lt_10pts"] = None if not il else (abs(il["diff"]) < 0.10)
    out["verdicts"] = v
    return out


def fmt(r):
    if r is None or not isinstance(r, dict):
        return "—"
    if "auc" in r:
        if r["auc"] is None:
            return f"untestable ({r['n_pos']}+/{r['n_neg']}−)"
        return f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] ({r['n_pos']}+/{r['n_neg']}−)"
    return json.dumps(r)


def write_md(o, path):
    L = ["# Replication run: results", "",
         f"Labelled {o['n_labelled']} of {o['n_items']} prompts. Unclosed reasoning (no </think> "
         f"within 4,096 tokens): {o['unclosed_think']}.", "",
         "## Against the paper (CI = Hanley–McNeil 95%)", "",
         "| cell | readout | paper | ours | CI contains paper? |", "|---|---|---|---|---|"]
    for c in o["paper_comparison"]:
        L.append(f"| {c['cell']} | {c['readout']} | {c['paper']:.3f} | {fmt(c['ours'])} | "
                 f"{c['ci_contains_paper']} |")
    L += ["", "## Marker rates", "", "| cell | n | marked | rate | paper |", "|---|---|---|---|---|"]
    for k, c in o["cells"].items():
        pr, mr = c.get("paper_marker_rate"), c["marker_rate"]
        L.append(f"| {k} | {c['n']} | {c['n_pos']} | {'—' if mr is None else f'{mr:.3f}'} | "
                 f"{'—' if pr is None else f'{pr:.3f}'} |")
    L += ["", "## All readouts by cell", ""]
    for k, c in o["cells"].items():
        L.append(f"### {k}")
        for key, r in c.items():
            if isinstance(r, dict):
                L.append(f"- {key}: {fmt(r)}")
        L.append("")
    L += ["## Style swap (paired, same questions)", "", "| contrast | diff | 95% CI | pairs |", "|---|---|---|---|"]
    for k, r in o["style_swap"].items():
        L.append(f"| {k} | {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['n']} |")
    L += ["", "## Pre-registered verdicts", ""]
    for k, r in o["verdicts"].items():
        L.append(f"- {k}: {fmt(r) if isinstance(r, dict) else r}")
    L += ["", "## Checks", "", "```", json.dumps(o["checks"], indent=1)[:3000], "```"]
    write_text(path, "\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    o = analyse(args.run)
    write_text(os.path.join(args.run, "summary.json"), json.dumps(o, indent=1, default=str))
    write_md(o, os.path.join(args.run, "summary.md"))
    print(clean(open(os.path.join(args.run, "summary.md")).read()))


if __name__ == "__main__":
    main()
