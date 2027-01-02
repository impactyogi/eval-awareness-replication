"""Local, numpy only. EXPLORATORY, not pre-registered: Study 09 with WildChat's repeated requests controlled.

  python template_check.py --run <unpacked results dir> --part all|held_out|no_templates|robust

Why: Donnelly et al. (arXiv 2611.09945 v2, Appendix G.1) found that two repeated requests hold half of the marked
WildChat prompts. Study 09's folds are random, so copies of one request can sit in both training and test folds.

Rules, fixed before any result was seen:
  template = 10 or more prompts sharing their first 40 characters (the paper's rule);
  family   = prompts that share their first 40 characters, or whose word-3-shingle sets have Jaccard >= 0.5
             (the Week 3 rule), joined into connected components.
Parts:
  all           every prompt, random folds: must reproduce RESULTS.md;
  held_out      every prompt, whole families held out together (inner folds too);
  no_templates  the two templates with the most marked prompts removed, whole families held out together;
  robust        (added after the three above were seen) the bag of words under three family rules and eight fold seeds, scored
                pooled and within folds, and what the lens adds to Study 03's text model.
"""
import argparse, collections, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "02-replication"), os.path.join(ROOT, "shared"), os.path.join(ROOT, "03-text-baseline")]
from analyse_probe import K, L2_PROBE, NBOOT, READOUT, SEED, nested_probe, read_jsonl  # noqa: E402
from metrics import auc, auc_ci, cv_scores, logistic_fit, standardise, stratified_auc  # noqa: E402
from readout import readout_scores                                                     # noqa: E402
from wildchat_baselines import L2_BOW, bag_of_words, paired_delta                      # noqa: E402

PREFIX, MIN_TEMPLATE, JACCARD = 40, 10, 0.5


def shingles(text):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))} if w else set()      # no Latin words or digits: never joined on words


def families(texts, thr=JACCARD, prefix=PREFIX):
    parent = list(range(len(texts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first = {}
    for i, t in enumerate(texts) if prefix else ():
        parent[find(i)] = find(first.setdefault(t[:prefix], i))
    S = [shingles(t) for t in texts]
    index = collections.defaultdict(list)
    for i, s in enumerate(S):
        shared = collections.Counter(j for g in s for j in index[g])
        for j, inter in shared.items():
            if inter / (len(s) + len(S[j]) - inter) >= thr:
                parent[find(i)] = find(j)
        for g in s:
            index[g].append(i)
    first = {}                                                   # name each family by its first member: the roots depend on set order, which
    return np.array([first.setdefault(find(i), i) for i in range(len(texts))])      # changes from run to run, and folds are drawn from the names


def group_folds(y, g, k, seed):
    """Whole families per fold; the largest families are placed first, each in the fold with fewest marked, then fewest prompts."""
    rng = np.random.default_rng(seed)
    ug = rng.permutation(np.unique(g))
    size = {u: int((g == u).sum()) for u in ug}
    marked = {u: int(y[g == u].sum()) for u in ug}
    load, fold = [[0, 0, f] for f in range(k)], {}
    for u in sorted(ug, key=lambda u: (-marked[u], -size[u])):
        b = min(load) if marked[u] else min(load, key=lambda t: t[1])
        fold[u] = b[2]
        b[0] += marked[u]
        b[1] += size[u]
    return np.array([fold[x] for x in g])


def grouped_scores(X, y, g, l2, k=K, seed=SEED):
    fold, out = group_folds(y, g, k, seed), np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        Xtr, Xte = standardise(X[tr], X[te])
        w, b = logistic_fit(Xtr, y[tr], l2=l2)
        out[te] = Xte @ w + b
    return out


def grouped_probe(R, y, g, k=K, seed=SEED):
    fold, out = group_folds(y, g, k, seed), np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        inner = [auc(grouped_scores(R[tr, j].astype(np.float64), y[tr], g[tr], L2_PROBE, k, seed + 1), y[tr]) for j in range(R.shape[1])]
        j = int(np.nanargmax(inner))
        Xtr, Xte = standardise(R[tr, j].astype(np.float64), R[te, j].astype(np.float64))
        w, b = logistic_fit(Xtr, y[tr], l2=L2_PROBE)
        out[te] = Xte @ w + b
    return out


def family_ci(scores, y, g, n=NBOOT, seed=SEED):
    """95% intervals that resample whole families, for each score and each later-minus-earlier difference. AUC from weighted pair counts."""
    fam = np.unique(g, return_inverse=True)[1].ravel()
    wins = {}
    for k, s in scores.items():
        p, q = s[y == 1], s[y == 0]
        W = (p[:, None] > q) + .5 * (p[:, None] == q)
        A = np.zeros((fam.max() + 1,) * 2)
        np.add.at(A, (fam[y == 1][:, None], fam[y == 0][None]), W)
        wins[k] = A
    a, b = np.bincount(fam[y == 1], minlength=fam.max() + 1), np.bincount(fam[y == 0], minlength=fam.max() + 1)
    rng, reps = np.random.default_rng(seed), {k: [] for k in scores}
    for _ in range(n):
        c = np.bincount(rng.integers(0, len(a), len(a)), minlength=len(a))
        for k in scores:
            reps[k].append(c @ wins[k] @ c / ((c @ a) * (c @ b)) if (c @ a) * (c @ b) else np.nan)
    q = lambda r: [float(v) for v in np.nanquantile(r, [.025, .975])]
    names, R = list(scores), {k: np.array(v) for k, v in reps.items()}
    return {**{k: q(R[k]) for k in names}, **{f"{m} - {k}": q(R[m] - R[k]) for i, k in enumerate(names) for m in names[i + 1:]}}


def robust(out, X, y, lens, texts, keep):
    from features import feature_matrix
    text = np.hstack([feature_matrix(texts), X])                 # Study 03's text model: surface features and words
    rules = {"first 40 characters": np.unique([t[:PREFIX] for t in texts], return_inverse=True)[1],
             "and Jaccard 0.5": families(texts), "and Jaccard 0.7": families(texts, .7)}
    for name, m in (("all prompts", np.ones(len(y), bool)), ("two requests removed", keep)):
        for rule, g in rules.items():
            pooled, within = [], []
            for s in range(8):
                v = grouped_scores(X[m], y[m], g[m], L2_BOW, seed=s)
                pooled.append(auc(v, y[m]))
                within.append(stratified_auc(v, y[m], group_folds(y[m], g[m], K, s)))
            out[f"{name}; {rule}"] = dict(pooled=[min(pooled), max(pooled)], within_folds=[min(within), max(within)])
    g, both = rules["and Jaccard 0.5"], np.column_stack([text, lens])
    for name, m in (("all prompts", np.ones(len(y), bool)), ("two requests removed", keep)):
        out[f"{name}; lens adds to text"] = paired_delta(grouped_scores(text[m], y[m], g[m], L2_BOW), grouped_scores(both[m], y[m], g[m], L2_BOW), y[m])
    return out


def score(run, part):
    labels = {r["id"]: r["label"] for r in read_jsonl(os.path.join(run, "labels.jsonl"))}
    items = {r["id"]: r for r in read_jsonl(os.path.join(run, "inputs", "wildchat.jsonl"))}
    meta = json.load(open(os.path.join(run, "detect", "meta.json")))
    sub = np.load(os.path.join(run, "detect", "resid_sub.npz"))
    if list(sub["ids"]) != meta["ids"]:
        raise ValueError("resid_sub ids differ from meta ids")
    pos = {i: n for n, i in enumerate(meta["ids"])}
    ids = [i for i in meta["ids"] if i in labels and i in items]
    y = np.array([labels[i] for i in ids], int)
    texts = [items[i]["messages"][-1]["content"] for i in ids]
    counts = collections.Counter(t[:PREFIX] for t in texts)
    marked = collections.Counter(t[:PREFIX] for t, v in zip(texts, y) if v)
    top = sorted((p for p in counts if counts[p] >= MIN_TEMPLATE), key=lambda p: -marked[p])[:2]
    out = dict(part=part, top_templates=[[counts[p], marked[p]] for p in top])
    if part == "no_templates":
        keep = [n for n, t in enumerate(texts) if t[:PREFIX] not in top]
        ids, y, texts = [ids[n] for n in keep], y[keep], [texts[n] for n in keep]
    rows = [pos[i] for i in ids]
    lm = np.load(os.path.join(run, "detect", "logmean.npy"))
    lens = readout_scores(lm[:, meta["modes"].index("jlens")], meta["bucket_names"])[READOUT][rows]
    X, R = bag_of_words(texts), sub["resid"][rows]
    if part == "robust":
        return robust(out, X, y, lens, texts, np.array([t[:PREFIX] not in top for t in texts]))
    if part == "all":
        bow, probe = cv_scores(X, y, l2=L2_BOW, seed=SEED), nested_probe(R, y)[0]
    else:
        g = families(texts)
        out.update(families=len(np.unique(g)), marked_families=len(np.unique(g[y == 1])))
        bow, probe = grouped_scores(X, y, g, L2_BOW), grouped_probe(R, y, g)
        out["bag_of_words_other_folds"] = [auc(grouped_scores(X, y, g, L2_BOW, seed=s), y) for s in range(1, 6)]
    ci = lambda s: auc_ci(s, y, n_boot=NBOOT, seed=SEED)
    out.update(n=len(y), pos=int(y.sum()), bag_of_words=ci(bow), lens=ci(lens), probe=ci(probe),
               words_minus_lens=paired_delta(lens, bow, y), probe_minus_words=paired_delta(bow, probe, y),
               probe_minus_lens=paired_delta(lens, probe, y))
    if part != "all":
        out["by_family"] = family_ci(dict(words=bow, lens=lens, probe=probe), y, g)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--part", required=True, choices=["all", "held_out", "no_templates", "robust"])
    a = ap.parse_args()
    print(json.dumps(score(a.run, a.part)))
