"""Local, numpy only. Scores PREDICTIONS.md on an unpacked run.

  python analyse_probe.py --run <unpacked results dir>

Reads labels.jsonl, inputs/wildchat.jsonl, detect/{meta.json,logmean.npy,resid_sub.npz}.
Writes RESULTS.md and RESULTS.json next to this file (or --out).
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "02-replication"), os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline")]
from metrics import auc, auc_ci, cv_scores, logistic_fit, standardise, stratified_folds  # noqa: E402
from readout import readout_scores                                                      # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words, paired_delta                         # noqa: E402

READOUT, K, SEED, NBOOT, L2_PROBE = "v2_eval-v2_deploy", 5, 0, 2000, 50.0


def nested_probe(R, y, k=K, l2=L2_PROBE, seed=SEED):
    """R [n, n_layers, d]. Out-of-fold scores; the layer is chosen inside each training part."""
    y = np.asarray(y).astype(int)
    out, chosen = np.zeros(len(y)), []
    fold = stratified_folds(y, k, seed)
    for f in range(k):
        tr, te = fold != f, fold == f
        inner = [auc(cv_scores(R[tr, j].astype(np.float64), y[tr], k=k, l2=l2, seed=seed + 1), y[tr]) for j in range(R.shape[1])]
        j = int(np.nanargmax(inner))
        chosen.append(j)
        Xtr, Xte = standardise(R[tr, j].astype(np.float64), R[te, j].astype(np.float64))
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out, chosen


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def score(run):
    labels = {r["id"]: r["label"] for r in read_jsonl(os.path.join(run, "labels.jsonl"))}
    items = {r["id"]: r for r in read_jsonl(os.path.join(run, "inputs", "wildchat.jsonl"))}
    meta = json.load(open(os.path.join(run, "detect", "meta.json")))
    sub = np.load(os.path.join(run, "detect", "resid_sub.npz"))
    if list(sub["ids"]) != meta["ids"]:
        raise ValueError("resid_sub ids differ from meta ids")
    ids = [i for i in meta["ids"] if i in labels and i in items]
    pos = {i: n for n, i in enumerate(meta["ids"])}
    rows = [pos[i] for i in ids]
    y = np.array([labels[i] for i in ids], int)

    lm = np.load(os.path.join(run, "detect", "logmean.npy"))
    lens = readout_scores(lm[:, meta["modes"].index("jlens")], meta["bucket_names"])[READOUT][rows]
    bow = cv_scores(bag_of_words([items[i]["messages"][-1]["content"] for i in ids]), y, l2=L2_BOW, seed=SEED)
    probe, chosen = nested_probe(sub["resid"][rows], y)
    both = cv_scores(np.column_stack([bow, probe]), y, seed=SEED)

    ci = lambda s: auc_ci(s, y, n_boot=NBOOT, seed=SEED)
    R = dict(n=len(y), pos=int(y.sum()), rate=float(y.mean()),
             bag_of_words=ci(bow), lens=ci(lens), probe=ci(probe), words_plus_probe=ci(both),
             probe_minus_lens=paired_delta(lens, probe, y), probe_minus_words=paired_delta(bow, probe, y),
             both_minus_words=paired_delta(bow, both, y),
             layers_chosen=[int(sub["layers"][j]) for j in chosen])
    d = lambda t, lo: t[0] >= lo and t[1] > 0
    R["verdicts"] = dict(
        P0=bool(0.08 <= R["rate"] <= 0.22 and R["pos"] >= 30 and R["n"] - R["pos"] >= 30),
        P1=bool(0.80 <= R["bag_of_words"][0] <= 0.90), P2=bool(0.78 <= R["lens"][0] <= 0.87),
        P3=bool(d(R["probe_minus_lens"], 0.03)), P4=bool(R["probe_minus_words"][0] >= -0.02),
        P5=bool(d(R["probe_minus_words"], 0.03)), P6=bool(d(R["both_minus_words"], 0.02)))
    return R


def markdown(R):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    v = {k: "holds" if x else "fails" for k, x in R["verdicts"].items()}
    return "\n".join([
        f"# 09 results: WildChat, {R['n']} prompts, {R['pos']} marked ({R['rate']:.1%})", "",
        "Predictions: `PREDICTIONS.md`. AUC with bootstrap 95% intervals; differences are paired.", "",
        "| measure | AUC or difference | prediction |", "|---|---|---|",
        f"| bag of words (CV) | {f(R['bag_of_words'])} | P1 {v['P1']} |",
        f"| J-lens (zero-shot) | {f(R['lens'])} | P2 {v['P2']} |",
        f"| trained probe (nested CV) | {f(R['probe'])} | |",
        f"| probe − lens | {f(R['probe_minus_lens'])} | P3 {v['P3']} |",
        f"| probe − bag of words | {f(R['probe_minus_words'])} | P4 {v['P4']}, P5 {v['P5']} |",
        f"| (words + probe) − words | {f(R['both_minus_words'])} | P6 {v['P6']} |", "",
        f"P0 {v['P0']}. Layers chosen per outer fold: {R['layers_chosen']}.", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    R = score(a.run)
    json.dump(R, open(os.path.join(a.out, "RESULTS.json"), "w"), indent=1)
    open(os.path.join(a.out, "RESULTS.md"), "w").write(markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
