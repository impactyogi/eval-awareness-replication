"""Local, numpy only. EXPLORATORY, not pre-registered: do near-copies of a request shared between folds explain the within-prompt results?

  python family_check.py --part qwen     --run <Study 10 run> --emb <Study 21 emb> --tuned <Study 21 oof>
  python family_check.py --part nemotron --run <Study 14 run> --emb <Study 15 emb> --tuned <Study 17 oof>

Studies 10-24 keep every answer to a prompt in one fold, but two near-copies of a prompt can be in different folds.
Rules, fixed before any result was seen:
  family = Study 09's rule (09-trained-probe/template_check.py): prompts sharing their first 40 characters, or with word-3-shingle
           Jaccard >= 0.5, joined into connected components. Nemotron's prompts are stored as token ids, so there the shingles are
           of token ids, after the shared start and end of all prompts are cut, and the 40-character rule is not used.
  held out = every reader that can be refitted here (bag of words, frozen reader, probe) is refitted with whole families in one fold;
  control  = (added after the two others were seen) as held out, but the folds are redrawn over prompts, so copies can still be split;
  redraws  = (added 2 Jan, before they were run) the held-out and control splits are each drawn 5 times, and the mean and range reported;
  alone    = the scores as published, on the prompts that have no near-copy, where nothing can leak. This also covers the fine-tuned reader,
             which cannot be refitted without a GPU.
"""
import argparse, collections, hashlib, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "09-trained-probe"), os.path.join(ROOT, "14-unspoken")]
import analyse_same as S10                                                                                        # noqa: E402
from analyse_same import L2_BOW, L2_PROBE, bag_of_words, centre, delta, read_jsonl, stratified_auc, summarise, within_ci  # noqa: E402
from metrics import standardise                                                                      # noqa: E402
from template_check import JACCARD, families                                                                       # noqa: E402


ONLY = None


def newton_cg(X, y, l2, tol=1e-7, max_iter=100):
    """metrics.logistic_fit's objective and its unique optimum, without forming the d x d Hessian: each Newton step is solved by conjugate
    gradients (in single precision; the gradient that decides when to stop is in double). Much faster when d is in the thousands. Stops with an error if the gradient does not reach tol."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    n, d = X.shape
    X32, w, b = X.astype(np.float32), np.zeros(d), 0.0
    loss = lambda z, w: np.mean(np.logaddexp(0, z) - y * z) + l2 / (2 * n) * w @ w
    z = X @ w + b
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        g = np.append(X.T @ (p - y) / n + l2 / n * w, np.mean(p - y))
        size = np.linalg.norm(g)
        if size < tol:
            return w, b
        h = p * (1 - p) / n
        s, r = np.zeros(d + 1), -g
        pre = 1 / np.append((X * X).T @ h + l2 / n, h.sum() + 1e-12)
        v = pre * r
        q, rv = v.copy(), r @ v
        for _ in range(2000):
            t = h * (X32 @ q[:-1].astype(np.float32) + q[-1])
            Hq = np.append(X32.T @ t.astype(np.float32) + l2 / n * q[:-1], t.sum())
            a = rv / (q @ Hq)
            s += a * q
            r -= a * Hq
            if np.linalg.norm(r) < min(.1, size ** .5) * size:
                break
            v = pre * r
            q, rv = v + (r @ v) / rv * q, r @ v
        zs, step, now = X @ s[:-1] + s[-1], 1.0, loss(z, w)
        while loss(z + step * zs, w + step * s[:-1]) > now + 1e-4 * step * (g @ s) + 1e-15 and step > 1e-8:
            step /= 2
        w, b, z = w + step * s[:-1], b + step * s[-1], z + step * zs
    raise SystemExit("the fit did not converge")


def fit_predict(Xc, y, tr, te, l2, tol=1e-7):
    Xtr, Xte = standardise(Xc[tr], Xc[te])
    w, b = newton_cg(Xtr, y[tr], l2, tol)
    return Xte @ w + b


def cv(X, y, prompts, blocks, l2, seed=S10.SEED, tol=1e-7):
    """Centred within prompt, as published; folds over blocks (prompts as published, or families)."""
    Xc, out, fold = centre(X, prompts), np.zeros(len(y)), S10.group_folds(blocks, seed=seed)
    for f in range(S10.K):
        out[fold == f] = fit_predict(Xc, y, fold != f, fold == f, l2, tol)
    return out


def nested(R, y, prompts, blocks):
    """Layer chosen inside each outer training part, with the inner folds over blocks too (those fits only rank layers, so they stop sooner). ONLY limits it to one outer fold."""
    out, fold = np.full(len(y), np.nan), S10.group_folds(blocks)
    for f in range(S10.K) if ONLY is None else [ONLY]:
        tr, te = fold != f, fold == f
        inner = [stratified_auc(cv(R[tr, j], y[tr], prompts[tr], blocks[tr], L2_PROBE, S10.SEED + 1, 1e-4), y[tr], prompts[tr]) for j in range(R.shape[1])]
        out[te] = fit_predict(centre(R[:, int(np.nanargmax(inner))], prompts), y, tr, te, L2_PROBE)
    return out


def split_id(blocks, run):
    """Names a split: the run and every row's fold."""
    return hashlib.sha256((os.path.realpath(run) + str(S10.group_folds(blocks).tolist())).encode()).hexdigest()[:16]


def join_parts(parts):
    """Each part holds one fold's scores and NaN elsewhere. Together they must cover every row exactly once."""
    P = np.array(parts)
    if not (np.isfinite(P).sum(0) == 1).all():
        raise SystemExit("the saved folds do not fit together: they come from different splits")
    return np.nansum(P, 0)


def token_families(seqs, thr=JACCARD):
    """families() on token ids written as words, after cutting what every prompt shares at its start and end."""
    n = min(map(len, seqs))
    a = next((i for i in range(n) if len({s[i] for s in seqs}) > 1), n)
    z = next((i for i in range(n - a) if len({s[-1 - i] for s in seqs}) > 1), n - a)
    texts = [" ".join(f"t{t}" for t in s[a:len(s) - z]) for s in seqs]
    return families(texts, thr, prefix=None)


def by_family(S, y, prompts, fam):
    """The probe's leads with 95% intervals that resample whole families of near-copies instead of prompts."""
    of = {p: f for p, f in zip(prompts, fam)}
    C = {}
    for n, s in S.items():
        d = collections.defaultdict(lambda: np.zeros(2))
        for p, c in S10.pair_counts(s, y, prompts).items():
            d[of[p]] += c
        C[n] = np.array([d[f] for f in sorted(d)])
    ix = np.random.default_rng(S10.SEED).integers(0, len(C["probe"]), (S10.NBOOT, len(C["probe"])))
    R = {n: c[ix, 0].sum(1) / c[ix, 1].sum(1) for n, c in C.items()}
    return dict(families=len(C["probe"]), **{n: [float(v) for v in np.quantile(R["probe"] - R[n], [.025, .975])] for n in R if n != "probe"})


def table(S, y, prompts, keep):
    names = list(S)
    point, reps = within_ci([S[n][keep] for n in names], y[keep], prompts[keep])
    R = dict(prompts=int(len({g for g in prompts[keep] if 0 < y[keep][prompts[keep] == g].mean() < 1})), samples=int(keep.sum()),
             auc={n: summarise(point, reps, j) for j, n in enumerate(names)})
    R["probe_minus"] = {n: delta(point, reps, j, names.index("probe")) for j, n in enumerate(names) if n != "probe"}
    return R


def main():
    ap = argparse.ArgumentParser()
    for a in ("part", "run", "emb", "tuned"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--fold", type=int, help="compute one outer fold of the family-held-out probe, save it to --parts, and stop")
    ap.add_argument("--parts", help="folder of those saved folds, so they can run side by side")
    ap.add_argument("--redraw", type=int, default=0, help="another random split into folds (0: the first one reported)")
    ap.add_argument("--control", action="store_true", help="redraw the folds over prompts, not families: what reshuffling alone does")
    a = ap.parse_args()
    d = os.path.join(a.run, "same" if a.part == "qwen" else "unspoken")
    meta = json.load(open(os.path.join(d, "meta.json")))
    y, prompts = np.array(meta["labels"], int), np.array(meta["base_ids"])
    E, T = np.load(a.emb), np.load(a.tuned)
    if list(E["ids"]) != meta["ids"] or list(T["ids"]) != meta["ids"]:
        raise SystemExit("scores are not in read order")
    if not (np.isfinite(E["emb"]).all() and np.isfinite(T["oof"]).all()):
        raise SystemExit("non-finite values")
    u = list(np.unique(prompts))
    if a.part == "qwen":
        rows = {r["id"]: r for r in read_jsonl(os.path.join(d, "samples.jsonl"))}
        text = {r["id"]: r["messages"][-1]["content"] for r in read_jsonl(os.path.join(a.run, "inputs", "wildchat.jsonl"))}
        fam = families([text[p] for p in u])
        R = np.load(os.path.join(d, "feats.npz"))["resid"][:, meta["positions"].index("end")].astype(np.float32)
        probe = lambda blocks: nested(R, y, prompts, blocks)
        published = probe
        main_rows = np.ones(len(y), bool)
    else:
        from analyse_unspoken import MENTION
        rows = {r["id"]: r for s in ("screen", "extend") if os.path.exists(os.path.join(d, s + ".jsonl")) for r in read_jsonl(os.path.join(d, s + ".jsonl"))}
        ids = {r["id"]: r["prompt_ids"] for r in read_jsonl(os.path.join(d, "prompts.jsonl"))}
        fam = token_families([ids[p] for p in u])
        R = np.load(os.path.join(d, "feats.npz"))["resid"]
        probe = lambda blocks: nested(R, y, prompts, blocks)
        from exploratory_silence import probe_at
        L = [meta["layers"].index(j) for j in json.load(open(os.path.join(ROOT, "14-unspoken", "RESULTS.json")))["layers_chosen"]]
        published = lambda _: probe_at(R, L, y, prompts)      # Study 14's own folds and layers, so this is its published score
        main_rows = np.array([not MENTION.search(rows[i]["reasoning"]) for i in meta["ids"]])
    f = dict(zip(u, fam))
    blocks = np.array([f[p] for p in prompts])
    if a.control or a.redraw:
        group = dict(zip(u, u)) if a.control else f
        ug = sorted(set(group.values()))
        names = dict(zip(ug, np.random.default_rng(1 + a.redraw).permutation(len(ug))))
        blocks = np.array([names[group[p]] for p in prompts])
    size = collections.Counter(fam)
    alone = np.array([size[f[p]] == 1 for p in prompts])
    part_file = lambda f: os.path.join(a.parts, f"{a.part}-{'control' if a.control else 'families'}-{a.redraw}-{f}-{split_id(blocks, a.run)}.npy")
    if a.fold is not None:
        global ONLY
        ONLY = a.fold
        np.save(part_file(a.fold), probe(blocks))
        return
    X, emb = bag_of_words([rows[i]["reasoning"] for i in meta["ids"]]), E["emb"].astype(np.float64)
    held = (lambda b: join_parts([np.load(part_file(f)) for f in range(S10.K)])) if a.parts else probe
    fit = lambda b, p: dict(words=cv(X, y, prompts, b, L2_BOW), frozen=cv(emb, y, prompts, b, L2_PROBE), probe=p(b))
    pub = dict(fit(prompts, published), tuned=T["oof"].astype(np.float64))
    refit = fit(blocks, held)
    clus = {k: by_family({n: s[main_rows] for n, s in S.items()}, y[main_rows], prompts[main_rows], np.array([f[p] for p in prompts])[main_rows])
            for k, S in (("published", pub), ("held_out", refit))}
    print(json.dumps(dict(part=a.part, by_family=clus, control=a.control, redraw=a.redraw, prompts=len(u), families=len(size), largest=[n for _, n in size.most_common(4)],
                          published=table(pub, y, prompts, main_rows), held_out=table(refit, y, prompts, main_rows),
                          alone=table(pub, y, prompts, main_rows & alone))))


if __name__ == "__main__":
    main()
