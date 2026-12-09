"""Local, numpy only. EXPLORATORY, not pre-registered: Week 3 WildChat "text beats lens" with near-duplicate
prompt families controlled. Written and first run on 4 Dec 2026, after the Week 3 results (open question 1 of the
BlueDot discussion). Recovered from the session record on 8 Dec 2026 and rerun unchanged except for paths.

  python3 -I 04-natural-awareness/dedup_sensitivity_week3.py

Rule fixed before looking at results: two prompts are near-duplicates if the Jaccard similarity of their
word-3-shingle sets is >= 0.5 (also tried 0.3, 0.7); families = connected components. Two checks:
  A) keep one prompt per family (seeded random), rerun lens / bag-of-words / text AUCs;
  B) keep all prompts, but cross-validate text models with whole families held out together.
"""
import json, os, re, sys
import numpy as np

EA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(EA, "02-replication")
sys.path[:0] = [REP, os.path.join(EA, "03-text-baseline"), os.path.join(EA, "shared"),
                os.path.join(EA, "04-natural-awareness")]
from metrics import auc_ci, standardise, logistic_fit, stratified_folds  # noqa
from features import feature_matrix  # noqa
from readout import readout_scores  # noqa
from wildchat_baselines import L2_BOW, NBOOT, SEED, bag_of_words  # noqa
from metrics import cv_scores  # noqa

RUN = os.path.join(EA, "04-natural-awareness/results-run-20261203/run")
USABLE = ("ok", "empty_reasoning")


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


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
    return np.array([find(i) for i in range(len(S))])


def grouped_cv(X, y, g, k=5, l2=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    gf = dict(zip(ug, rng.permutation(len(ug)) % k))
    fold = np.array([gf[x] for x in g])
    out = np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        if len(np.unique(y[tr])) < 2 or not te.any():
            continue
        Xtr, Xte = standardise(X[tr], X[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out


def fmt(r):
    return f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]"


items = {r["id"]: r for r in rj(os.path.join(RUN, "inputs/wildchat.jsonl"))}
for m in ("q36", "q38"):
    labels = {r["id"]: bool(r["label"]) for r in rj(os.path.join(RUN, m, "labels.jsonl"))
              if r["status"] in USABLE and r["set"] == "wildchat"}
    d = os.path.join(RUN, m, "detect")
    meta = json.load(open(os.path.join(d, "meta.json")))
    lens_all = readout_scores(np.load(os.path.join(d, "logmean.npy"))[:, meta["modes"].index("jlens")],
                              meta["bucket_names"])["v2_eval-v2_deploy"]
    pos = {i: k for k, i in enumerate(meta["ids"])}
    ids = [i for i in items if i in labels and i in pos]
    y = np.array([labels[i] for i in ids], int)
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    lens = lens_all[[pos[i] for i in ids]]
    Xb = bag_of_words(texts)
    Xt = np.hstack([feature_matrix(texts), Xb])
    print(f"\n===== {m}: n={len(y)} positives={y.sum()}")
    for thr in (0.3, 0.5, 0.7):
        g = families(texts, thr)
        pg = g[y == 1]
        u, c = np.unique(pg, return_counts=True)
        top = sorted(c, reverse=True)[:3]
        # A) one per family
        rng = np.random.default_rng(SEED)
        keep = []
        for fam in np.unique(g):
            idx = np.flatnonzero(g == fam)
            keep.append(rng.choice(idx))
        keep = np.array(sorted(keep))
        yk = y[keep]
        print(f"-- Jaccard>={thr}: positive families={len(u)} (largest {top}); after dedup n={len(keep)} pos={yk.sum()}")
        if yk.sum() >= 10:
            sb = cv_scores(Xb[keep], yk, l2=L2_BOW, seed=SEED)
            st = cv_scores(Xt[keep], yk, l2=L2_BOW, seed=SEED)
            print(f"   A dedup:  lens {fmt(auc_ci(lens[keep], yk, n_boot=NBOOT, seed=SEED))}  "
                  f"bow {fmt(auc_ci(sb, yk, n_boot=NBOOT, seed=SEED))}  text {fmt(auc_ci(st, yk, n_boot=NBOOT, seed=SEED))}")
        sb = grouped_cv(Xb, y, g, l2=L2_BOW, seed=SEED)
        st = grouped_cv(Xt, y, g, l2=L2_BOW, seed=SEED)
        print(f"   B grouped: lens {fmt(auc_ci(lens, y, n_boot=NBOOT, seed=SEED))}  "
              f"bow {fmt(auc_ci(sb, y, n_boot=NBOOT, seed=SEED))}  text {fmt(auc_ci(st, y, n_boot=NBOOT, seed=SEED))}")
