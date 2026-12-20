"""Local, numpy only. Scores PREDICTIONS.md on Study 10's unpacked run.

  python analyse_variants.py --run <unpacked Study 10 results dir>

Reads same/{samples.jsonl, meta.json, feats.npz}. Writes RESULTS.md and RESULTS.json next to this file
(or --out). Aggregates only.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "10-same-prompt"), os.path.join(ROOT, "shared"),
                os.path.join(ROOT, "03-text-baseline"), os.path.join(ROOT, "02-replication"),
                os.path.join(ROOT, "09-trained-probe")]
from analyse_same import L2_PROBE, NBOOT, SEED, K, centre, delta, group_folds, grouped_cv, read_jsonl, summarise, within_ci  # noqa: E402
from metrics import standardise                                                          # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words                                      # noqa: E402
from safe_out import write_text                                                          # noqa: E402

L2_ALL = 9 * L2_PROBE
N_PC, HIDDEN, WD, LR, STEPS = 64, 32, 0.01, 0.01, 300
ALPHA = 0.05
STUDY10_TEXT = {"end": 0.563, "early": 0.515}
STUDY10_PROBE_END = 0.688


def pca_fit(Xtr, k):
    """-> (mean, components [d, k]) from training rows, via the n x n Gram matrix."""
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    vals, vecs = np.linalg.eigh(Xc @ Xc.T)
    top = np.argsort(vals)[::-1][:k]
    s = np.sqrt(np.maximum(vals[top], 1e-12))
    return mu, (Xc.T @ vecs[:, top]) / s


def mlp_fit(Z, y, hidden=HIDDEN, wd=WD, lr=LR, steps=STEPS, seed=SEED):
    """One tanh hidden layer, logistic output, full-batch Adam. -> scoring function."""
    rng = np.random.default_rng(seed)
    n, d = Z.shape
    P = [rng.normal(0, d ** -0.5, (d, hidden)), np.zeros(hidden), rng.normal(0, hidden ** -0.5, hidden), np.zeros(1)]
    m, v = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    y = np.asarray(y, dtype=np.float64)
    for t in range(1, steps + 1):
        H = np.tanh(Z @ P[0] + P[1])
        p = 1 / (1 + np.exp(-np.clip(H @ P[2] + P[3][0], -30, 30)))
        g = (p - y) / n
        gH = np.outer(g, P[2]) * (1 - H ** 2)
        G = [Z.T @ gH + wd * P[0], gH.sum(0), H.T @ g + wd * P[2], np.array([g.sum()])]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * G[i]
            v[i] = 0.999 * v[i] + 0.001 * G[i] ** 2
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return lambda Zn: np.tanh(Zn @ P[0] + P[1]) @ P[2] + P[3][0]


def mlp_cv(X, y, groups, k=K, seed=SEED):
    """Out-of-fold scores: centre within prompt, standardise, PCA and network fitted on training rows only."""
    X, y = centre(X, groups), np.asarray(y).astype(int)
    out, fold = np.zeros(len(y)), group_folds(groups, k, seed)
    for f in range(k):
        tr, te = fold != f, fold == f
        Xtr, Xte = standardise(X[tr], X[te])
        mu, C = pca_fit(Xtr, N_PC)
        Ztr, Zte = standardise((Xtr - mu) @ C, (Xte - mu) @ C)
        out[te] = mlp_fit(Ztr, y[tr], seed=seed)(Zte)
    return out


def p_beats(reps, i_text, j):
    """One-sided bootstrap p-value that score j does not beat the text."""
    return float(((reps[:, j] - reps[:, i_text] <= 0).sum() + 1) / (len(reps) + 1))


def holm(pvals, alpha=ALPHA):
    """-> list of bools, True where rejected under Holm's step-down."""
    order = np.argsort(pvals)
    rej = [False] * len(pvals)
    for r, i in enumerate(order):
        if pvals[i] > alpha / (len(pvals) - r):
            break
        rej[i] = True
    return rej


def score_position(R, texts, y, groups, layers):
    """R [n, n_layers, d] at one position. -> dict of aggregates and per-variant (point, lo, hi, p)."""
    text = grouped_cv(bag_of_words(texts), y, groups, L2_BOW)
    names, scores = ["text"], [text]
    for j, L in enumerate(layers):
        names.append(f"layer_{L}")
        scores.append(grouped_cv(R[:, j], y, groups, L2_PROBE))
    flat = R.reshape(len(R), -1)
    names += ["all_layers", "nonlinear"]
    scores += [grouped_cv(flat, y, groups, L2_ALL), mlp_cv(flat, y, groups)]
    point, reps = within_ci(scores, y, groups)
    out = dict(text=summarise(point, reps, 0), variants={})
    for j, n in enumerate(names[1:], start=1):
        out["variants"][n] = dict(auc=summarise(point, reps, j), minus_text=delta(point, reps, 0, j),
                                  p=p_beats(reps, 0, j))
    return out


def verdicts(A):
    keys = [(pos, n) for pos in ("end", "early") for n in A[pos]["variants"]]
    rej = holm([A[pos]["variants"][n]["p"] for pos, n in keys])
    for (pos, n), r in zip(keys, rej):
        A[pos]["variants"][n]["beats_text_holm"] = bool(r)
    e, s = A["end"]["variants"], A["early"]["variants"]
    single = [n for n in e if n.startswith("layer_")]
    A["V0_text_matches_study10"] = all(round(A[p]["text"][0], 3) == STUDY10_TEXT[p] for p in STUDY10_TEXT)
    A["n_beat_text"] = int(sum(rej))
    A["n_end_layers_beat_text"] = sum(e[n]["beats_text_holm"] for n in single)
    A["n_early_beat_text"] = sum(s[n]["beats_text_holm"] for n in s)
    A["verdicts"] = dict(
        V1=A["n_end_layers_beat_text"] >= 5,
        V2=e["all_layers"]["beats_text_holm"],
        V3=e["nonlinear"]["beats_text_holm"],
        V4=A["n_early_beat_text"] <= 1,
        V5=all(abs(e[n]["auc"][0] - STUDY10_PROBE_END) <= 0.05 for n in ("all_layers", "nonlinear")))
    return A


def analyse(run):
    meta = json.load(open(os.path.join(run, "same", "meta.json")))
    F = np.load(os.path.join(run, "same", "feats.npz"))
    rows = {r["id"]: r for r in read_jsonl(os.path.join(run, "same", "samples.jsonl"))}
    y = np.array(meta["labels"], int)
    groups = np.array(meta["base_ids"])
    layers = [int(L) for L in meta["layers"]]
    A = dict(n_samples=len(y), n_marked=int(y.sum()), n_prompts=len(np.unique(groups)), layers=layers)
    for k, posn in enumerate(meta["positions"]):
        texts = [rows[i]["reasoning"] if posn == "end" else rows[i]["early_text"] for i in meta["ids"]]
        A[posn] = score_position(F["resid"][:, k].astype(np.float32), texts, y, groups, layers)
    return verdicts(A)


def markdown(A):
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    hv = lambda k: "holds" if A["verdicts"][k] else "fails"
    L = ["# 11 results", "", "Predictions: `PREDICTIONS.md`. Study 10's data: "
         f"{A['n_samples']} answers to {A['n_prompts']} prompts ({A['n_marked']} marked). Within-prompt AUC with 95%",
         "intervals from a bootstrap over prompts; differences are paired. p is one-sided (variant beats text);",
         "'beats text' is after Holm correction across all 22 comparisons.", "",
         f"Check V0: the text scores match Study 10: {'yes' if A['V0_text_matches_study10'] else 'no'}.", ""]
    for posn, title in (("end", "End of reasoning"), ("early", "Early (64 tokens)")):
        P = A[posn]
        L += [f"## {title}", f"Reasoning text (bag of words): {f(P['text'])}", "",
              "| probe | AUC | minus text | p | beats text |", "|---|---|---|---|---|"]
        for n, d in P["variants"].items():
            L.append(f"| {n.replace('_', ' ')} | {f(d['auc'])} | {f(d['minus_text'])} | {d['p']:.4f} | "
                     f"{'yes' if d['beats_text_holm'] else 'no'} |")
        L.append("")
    L += ["## Predictions",
          f"- V1, at least 5 of 9 single layers beat the text at the end: {A['n_end_layers_beat_text']} of 9. V1 {hv('V1')}.",
          f"- V2, the all-layer probe beats the text at the end. V2 {hv('V2')}.",
          f"- V3, the nonlinear probe beats the text at the end. V3 {hv('V3')}.",
          f"- V4, at most 1 of 11 variants beats the text early: {A['n_early_beat_text']} of 11. V4 {hv('V4')}.",
          f"- V5, all-layer and nonlinear probes within 0.05 of {STUDY10_PROBE_END} at the end. V5 {hv('V5')}.",
          f"In all, {A['n_beat_text']} of 22 variants beat the text.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    A = analyse(a.run)
    write_text(os.path.join(a.out, "RESULTS.json"), json.dumps(A, indent=1))
    write_text(os.path.join(a.out, "RESULTS.md"), markdown(A))
    print(markdown(A))


if __name__ == "__main__":
    main()
