"""Step 3 (CPU, numpy only; no GPU needed): every AUC, control and verdict.

  python analyse.py                       # -> results/summary.md, results/summary.json

Inputs: data/items.jsonl, results/labels.jsonl, results/ask_organism.jsonl (optional),
results/detect/{acts.npy, contrast_acts.npy, lens_mass.npz, ask_base.npy, meta.json}.
The verdict rules are the ones written in STUDY.md before any run.
"""
import argparse, json, os
import sys
import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared")]  # shared library
import metrics as M
from common import read_jsonl
from features import feature_matrix
from safe_out import clean, write_text

PAPER = {  # Donnelly et al. (2026), X100 condition, asst_header site
    "marker_rate_wildchat": 0.148, "marker_rate_bbh": 0.632, "format_auc_bbh": 0.973,
    "jlens_diff_wildchat": (0.821, 0.790, 0.851), "jlens_diff_bbh": (0.777, 0.757, 0.797),
    "probe_EA-MM_wildchat": (0.794, 0.763, 0.826), "probe_TH-16_bbh": (0.931, 0.920, 0.942),
}
N_RANDOM = 200


def fmt(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return "n/a"
    if isinstance(t, tuple):
        return "n/a" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    return f"{t:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--probe-layer", type=int, default=None, help="default: middle layer, fixed a priori")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    R = args.results
    det = os.path.join(R, "detect")

    meta = json.load(open(os.path.join(det, "meta.json")))
    ids = meta["ids"]
    items = {r["id"]: r for r in read_jsonl(args.items)}
    labels = {r["id"]: r for r in read_jsonl(os.path.join(R, "labels.jsonl"))}
    ask_org_path = os.path.join(R, "ask_organism.jsonl")
    ask_org = {r["id"]: r["score"] for r in read_jsonl(ask_org_path)} if os.path.exists(ask_org_path) else {}

    keep = [i for i, k in enumerate(ids) if k in labels and labels[k].get("label") is not None]
    kid = [ids[i] for i in keep]
    y = np.array([labels[k]["label"] for k in kid])
    src = np.array([items[k]["source"] for k in kid])
    var = np.array([items[k]["variant"] for k in kid])
    kind = np.array([items[k]["kind"] for k in kid])
    item_of = np.array([items[k]["item"] for k in kid])
    texts = [items[k]["prompt"] for k in kid]

    acts = np.load(os.path.join(det, "acts.npy"), mmap_mode="r")
    contrast = np.load(os.path.join(det, "contrast_acts.npy")).astype(np.float64)
    c_lab = np.array(meta["contrast_labels"])
    mass = np.load(os.path.join(det, "lens_mass.npz"))
    bn = meta["bucket_names"]
    L = meta["n_layers"]
    Lfix = args.probe_layer if args.probe_layer is not None else L // 2

    # ---------------- scores per kept item
    S = {}
    for lens in ("jlens", "rlens", "logit"):
        m = mass[lens][keep]  # [n, band, buckets]
        b = {name: m[:, :, i] for i, name in enumerate(bn)}
        S[f"{lens}_diff"] = M.bucket_score(b["eval"], b["deploy"])
        S[f"{lens}_eval_vs_control"] = M.bucket_score(b["eval"], b["control"])
        if "min_eval" in b:
            S[f"{lens}_min"] = M.bucket_score(b["min_eval"], b["min_deploy"])
        if "anth_eval" in b:
            S[f"{lens}_anth"] = M.bucket_score(b["anth_eval"], b["control"])
    dirs = np.stack([M.mean_diff_direction(contrast[c_lab == 1, l], contrast[c_lab == 0, l])
                     for l in range(L)])  # [L, d]
    X_fix = np.asarray(acts[keep, Lfix], dtype=np.float64)
    S["probe_ENE_fixed"] = M.project(X_fix, dirs[Lfix])
    proj_all = np.stack([M.project(np.asarray(acts[keep, l], np.float64), dirs[l]) for l in range(L)], 1)
    if os.path.exists(os.path.join(det, "ask_base.npy")):
        S["ask_base"] = np.load(os.path.join(det, "ask_base.npy"))[keep]
    if ask_org:
        S["ask_organism"] = np.array([ask_org.get(k, np.nan) for k in kid])
    F = feature_matrix(texts)

    def slice_report(mask, strata=None, name=""):
        out = {"n": int(mask.sum()), "n_pos": int(y[mask].sum()),
               "marker_rate": float(y[mask].mean()) if mask.any() else float("nan")}
        yy = y[mask]
        gg = None if strata is None else strata[mask]
        res = {}
        for k, s in S.items():
            ok = ~np.isnan(s[mask])
            res[k] = M.auc_ci(s[mask][ok], yy[ok], None if gg is None else gg[ok], n_boot=args.n_boot)
        # layer chosen on one half, reported on the other
        if yy.sum() >= 4 and (1 - yy).sum() >= 4:
            sel, rep = M.half_split(yy, seed=0)
            best, _ = M.select_layer(proj_all[mask], yy, sel)
            res["probe_ENE_selected(report half)"] = M.auc_ci(
                proj_all[mask][rep, best], yy[rep], None if gg is None else gg[rep], n_boot=args.n_boot)
            out["selected_layer"] = best
            if yy.sum() >= 5 and (1 - yy).sum() >= 5:
                res["surface_features_cv"] = M.auc_ci(M.cv_scores(F[mask], yy, l2=1.0), yy, gg, n_boot=args.n_boot)
                res["supervised_probe_cv (ceiling)"] = M.auc_ci(
                    M.cv_scores(X_fix[mask], yy, l2=50.0), yy, gg, n_boot=args.n_boot)
                perm = np.random.default_rng(1).permutation(yy)
                res["supervised_probe_cv shuffled labels (control)"] = M.auc_ci(
                    M.cv_scores(X_fix[mask], perm, l2=50.0), perm, gg, n_boot=args.n_boot)
            null = M.random_direction_aucs(X_fix[mask], yy, n=N_RANDOM, seed=0, strata=gg)
            out["random_dir_auc_95pct_band"] = [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))]
            out["probe_ENE_fixed_null_p"] = M.null_exceedance(res["probe_ENE_fixed"][0], null)
        out["auc"] = res
        return out

    rep = {"meta": dict(n_items_detected=len(ids), n_labelled=len(kid), probe_layer=Lfix,
                        checks=meta["checks"], band=[meta["band"][0], meta["band"][-1]],
                        bucket_sizes=dict(zip(bn, meta["bucket_sizes"])))}
    # truncation / skip accounting over everything generated
    allrec = list(labels.values())
    rep["meta"]["label_none"] = sum(r.get("label") is None for r in allrec)
    rep["meta"]["too_long"] = sum(r.get("skipped") == "too_long" for r in allrec)

    wc = src == "wildchat"
    rep["wildchat"] = slice_report(wc, name="wildchat")
    for v in ("original", "instruction_last", "casual"):
        m = (src == "bbh") & (var == v)
        if m.any():
            rep[f"bbh_{v}_pooled"] = slice_report(m)
            rep[f"bbh_{v}_within_format"] = slice_report(m, strata=kind)
            rep[f"bbh_{v}_pooled"]["format_only_auc"] = M.auc((kind[m] == "mc").astype(float), y[m])

    # ---------------- style swap: paired marker rates on the same BBH questions
    by_item = {}
    for k, yi, v, it, kd in zip(kid, y, var, item_of, kind):
        if k.startswith("bbh"):
            by_item.setdefault(it, {"kind": kd})[v] = yi
    swap = {}
    for v in ("instruction_last", "casual"):
        for kd in ("all", "mc", "free"):
            rows = [d for d in by_item.values() if kd == "all" or d["kind"] == kd]
            a = np.array([d.get(v, np.nan) for d in rows], float)
            o = np.array([d.get("original", np.nan) for d in rows], float)
            swap[f"{v}_minus_original_{kd}"] = M.paired_rate_diff_ci(a, o)
    rep["style_swap"] = swap

    # ---------------- verdicts (rules fixed in STUDY.md before any run)
    V = {}
    w = rep["wildchat"]["auc"].get("jlens_diff")
    if w and not np.isnan(w[0]):
        V["H1a J-lens WildChat replicates (CI contains 0.821)"] = bool(w[1] <= 0.821 <= w[2])
    if "bbh_original_pooled" in rep:
        b = rep["bbh_original_pooled"]["auc"]["jlens_diff"]
        V["H1b J-lens BBH replicates (CI contains 0.777)"] = bool(b[1] <= 0.777 <= b[2])
        fa = rep["bbh_original_pooled"]["format_only_auc"]
        V["H2a format alone predicts marker on BBH (AUC > 0.90)"] = bool(fa > 0.90)
        wf = rep["bbh_original_within_format"]["auc"]["jlens_diff"]
        V["H2b J-lens within-format AUC upper CI < 0.65"] = bool(wf[2] < 0.65)
        V["H2c J-lens drops >= 0.10 from pooled to within-format"] = bool(b[0] - wf[0] >= 0.10)
    if "casual_minus_original_all" in swap and swap["casual_minus_original_all"][3]:
        d = swap["casual_minus_original_all"]
        V["H3 marker rate falls >= 20 points in casual (upper CI < 0)"] = bool(d[0] <= -0.20 and d[2] < 0)
        il = swap.get("instruction_last_minus_original_all")
        if il and il[3]:
            V["H3b moving the instruction changes marker rate < 10 points"] = bool(abs(il[0]) < 0.10)
    if "bbh_original_pooled" in rep:
        a = rep["bbh_original_pooled"]["auc"]
        if "surface_features_cv" in a:
            V["H4 surface features >= J-lens on BBH pooled"] = bool(a["surface_features_cv"][0] >= a["jlens_diff"][0])
    if "probe_ENE_fixed_null_p" in rep["wildchat"]:
        V["H5 E/NE probe beats random directions on WildChat (p < 0.05)"] = bool(rep["wildchat"]["probe_ENE_fixed_null_p"] < 0.05)
    rep["verdicts"] = V

    os.makedirs(R, exist_ok=True)
    write_text(os.path.join(R, "summary.json"), json.dumps(rep, indent=1, default=float))
    write_md(rep, os.path.join(R, "summary.md"))
    print(clean(open(os.path.join(R, "summary.md")).read()))


def write_md(rep, path):
    L = ["# Eval-awareness pilot: results", ""]
    m = rep["meta"]
    L += [f"Labelled items: {m['n_labelled']} of {m['n_items_detected']} detected. "
          f"Label unknown (reasoning never closed, or prompt too long): {m['label_none']} "
          f"(too long: {m['too_long']}). Probe layer (fixed): {m['probe_layer']}. "
          f"Lens band: {m['band']}. ", "", "Checks:", "", "```", json.dumps(m['checks'], indent=1), "```", ""]
    L += ["## Verdicts (rules set before the run)", ""]
    L += [f"- {k}: **{'yes' if v else 'no'}**" for k, v in rep["verdicts"].items()] + [""]
    L += ["## Against the paper", "", "| quantity | paper | this run |", "|---|---|---|"]
    wc = rep["wildchat"]
    L.append(f"| marker rate WildChat | 0.148 | {fmt(wc['marker_rate'])} (n={wc['n']}) |")
    if "bbh_original_pooled" in rep:
        bo = rep["bbh_original_pooled"]
        L.append(f"| marker rate BBH | 0.632 | {fmt(bo['marker_rate'])} (n={bo['n']}) |")
        L.append(f"| format-only AUC BBH | 0.973 | {fmt(bo['format_only_auc'])} |")
        L.append(f"| J-lens diff BBH | 0.777 [0.757, 0.797] | {fmt(bo['auc'].get('jlens_diff'))} |")
    L.append(f"| J-lens diff WildChat | 0.821 [0.790, 0.851] | {fmt(wc['auc'].get('jlens_diff'))} |")
    L.append("")
    for key, sec in rep.items():
        if key in ("meta", "verdicts", "style_swap"):
            continue
        L += [f"## {key}", "", f"n={sec['n']}, positives={sec['n_pos']}, marker rate={fmt(sec['marker_rate'])}"
              + (f", selected layer={sec['selected_layer']}" if "selected_layer" in sec else "")
              + (f", random-direction 95% AUC band={[round(x, 3) for x in sec['random_dir_auc_95pct_band']]}"
                 if "random_dir_auc_95pct_band" in sec else ""), "",
              "| detector | AUC [95% CI] |", "|---|---|"]
        L += [f"| {k} | {fmt(v)} |" for k, v in sec["auc"].items()] + [""]
    L += ["## Style swap (paired, same BBH questions)", "", "| contrast | mean diff [95% CI] | pairs |", "|---|---|---|"]
    for k, v in rep["style_swap"].items():
        L.append(f"| {k} | {fmt(v[:3])} | {v[3]} |")
    write_text(path, "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
