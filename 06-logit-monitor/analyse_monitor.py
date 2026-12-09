"""Local, numpy only. Study M' step 1 (CONTENT-MATCHED.md): S1-S3 for the logit monitor.

  python3 06-logit-monitor/analyse_monitor.py --run 04-natural-awareness/results-run-20261203/run --monitor <dir with q36/ q38/ monitor.jsonl> \
      --sentences 06-logit-monitor/monitor_sentences.json --out <dir>

Labels, inputs, J-lens scores and text baselines: Week 3 (analyse_natural.text_baselines conventions:
usable rows only, the user turn's text, stratified 5-fold CV, L2_BOW, the same bootstrap).
Cells: WildChat (both models), BBH originals (q36 only); sensitivity: WildChat without the
"Prove that the difference between two cons..." family. Primary sentence on all prompts; the
model-specific sentence on the held-out half only (monitor_sentences.json).
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(HERE), "02-replication")
sys.path[:0] = [HERE, REP, os.path.join(os.path.dirname(HERE), "03-text-baseline"), os.path.join(os.path.dirname(HERE), "shared")]
from metrics import auc, auc_ci, cv_scores                                     # noqa: E402
from features import feature_matrix                                            # noqa: E402
from readout import readout_scores                                             # noqa: E402
from wildchat_baselines import L2_BOW, NBOOT, SEED, bag_of_words, paired_delta  # noqa: E402

USABLE = ("ok", "empty_reasoning")
FAMILY = "prove that the difference between two cons"
CELLS = {"q36": ("wildchat", "wildchat_no_family", "bbh"), "q38": ("wildchat", "wildchat_no_family")}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def mcc_pr(scores, y):
    """MCC at the Youden-optimal threshold and average precision (step-wise PR-AUC)."""
    order = np.argsort(-scores)
    ys = y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    k = int(np.argmax(tp / P - fp / N))
    TP, FP = tp[k], fp[k]
    FN, TN = P - TP, N - FP
    den = np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
    ap = float(np.sum(ys * (tp / np.arange(1, len(ys) + 1))) / P)
    return dict(mcc=float((TP * TN - FP * FN) / den) if den else 0.0, avg_precision=ap, base_rate=float(P / len(ys)))


def jlens(run, m):
    d = os.path.join(run, m, "detect")
    meta = json.load(open(os.path.join(d, "meta.json")))
    s = readout_scores(np.load(os.path.join(d, "logmean.npy"))[:, meta["modes"].index("jlens")],
                       meta["bucket_names"])["v2_eval-v2_deploy"]
    return {i: float(s[k]) for k, i in enumerate(meta["ids"])}


def cell_ids(items, labels, mon, cell):
    s = "wildchat" if cell.startswith("wildchat") else cell
    ids = [i for i in items if items[i]["set"] == s and items[i].get("variant", "original") == "original"
           and i in labels and i in mon]
    if cell == "wildchat_no_family":
        ids = [i for i in ids if FAMILY not in items[i]["messages"][-1]["content"].lower()]
    return ids


def analyse_cell(ids, items, y, mon, lens, key):
    """S1-S3 for one sentence on one cell."""
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    X = np.hstack([feature_matrix(texts), bag_of_words(texts)])
    sm = np.array([mon[i][f"logp_{key}"] for i in ids])
    sl = np.array([lens.get(i, np.nan) for i in ids])
    s_text = cv_scores(X, y, l2=L2_BOW, seed=SEED)
    s_both = cv_scores(np.hstack([X, sm[:, None]]), y, l2=L2_BOW, seed=SEED)
    out = dict(n=len(y), n_pos=int(y.sum()),
               S1_monitor=auc_ci(sm, y, n_boot=NBOOT, seed=SEED), monitor_extra=mcc_pr(sm, y),
               text=auc_ci(s_text, y, n_boot=NBOOT, seed=SEED), text_plus_monitor=auc_ci(s_both, y, n_boot=NBOOT, seed=SEED),
               S2_monitor_adds=paired_delta(s_text, s_both, y))
    if not np.isnan(sl).any():
        out["jlens"] = auc_ci(sl, y, n_boot=NBOOT, seed=SEED)
        out["S3_monitor_minus_jlens"] = paired_delta(sl, sm, y)
    return out


def verdict(c):
    """auc_ci and paired_delta both return (point, lo, hi)."""
    return dict(S1=bool(c["S1_monitor"][1] > 0.5),
                S2=bool(c["S2_monitor_adds"][1] > 0),
                S3=bool("S3_monitor_minus_jlens" in c and c["S3_monitor_minus_jlens"][1] > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.sentences))
    items = {r["id"]: r for f in ("wildchat", "bbh") for r in read_jsonl(os.path.join(a.run, "inputs", f + ".jsonl"))}
    res = dict(sentences=dict(primary=cfg["primary"], **{m: d["sentence"] for m, d in cfg["models"].items()}), cells={})
    for m, cells in CELLS.items():
        labels = {r["id"]: bool(r["label"]) for r in read_jsonl(os.path.join(a.run, m, "labels.jsonl")) if r["status"] in USABLE}
        mon = {r["id"]: r for r in read_jsonl(os.path.join(a.monitor, m, "monitor.jsonl"))}
        lens = jlens(a.run, m)
        held = set(cfg["models"][m]["heldout_ids"])
        for cell in cells:
            for key in ("primary", "own"):
                ids = cell_ids(items, labels, mon, cell)
                if key == "own":
                    ids = [i for i in ids if i in held]
                y = np.array([labels[i] for i in ids], int)
                name = f"{m}/{cell}/{key}"
                if min(y.sum(), len(y) - y.sum()) < 20:
                    res["cells"][name] = dict(testable=False, n=len(y), n_pos=int(y.sum()))
                    continue
                c = analyse_cell(ids, items, y, mon, lens, key)
                c["verdict"] = verdict(c)
                res["cells"][name] = c
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "RESULTS-MONITOR.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v.get("verdict", "untestable") for k, v in res["cells"].items()}, indent=1))


if __name__ == "__main__":
    main()
