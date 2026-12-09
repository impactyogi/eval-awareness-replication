"""Pre-registered statistics (PLAN.md, safeguard 7). numpy and the standard library only."""
import math

import numpy as np

N_BOOT = 10_000


def mcnemar_exact(x, y):
    """Paired binary x, y (same units). Two-sided exact binomial test on the discordant pairs.
    -> dict(b = x1 y0, c = x0 y1, p)."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    assert x.shape == y.shape
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    n = b + c
    if n == 0:
        return dict(b=b, c=c, p=1.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return dict(b=b, c=c, p=min(1.0, 2 * tail))


def paired_bootstrap(x, y, n_boot=N_BOOT, seed=0):
    """mean(x) - mean(y) over paired units, percentile 95% CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert x.shape == y.shape and len(x) > 0
    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi))


def cluster_bootstrap(values, clusters, n_boot=N_BOOT, seed=0):
    """Mean of values, resampling whole clusters (e.g. prefixes in T4). -> mean, CI."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    keys = np.unique(clusters)
    groups = [values[clusters == k] for k in keys]
    sums = np.array([g.sum() for g in groups]); ns = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=float(values.mean()), lo=float(lo), hi=float(hi), n_clusters=len(keys))


def rank_p(real, randoms):
    """Permutation-style p against random directions, two-sided on magnitude:
    (1 + #|random| >= |real|) / (N + 1)."""
    randoms = np.abs(np.asarray(randoms, float))
    return (1 + int((randoms >= abs(real)).sum())) / (len(randoms) + 1)


def holm(pvals):
    """Holm-adjusted p-values, same order as given."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def gwet_ac1(a, b):
    """Two raters, binary labels."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    pa = float((a == b).mean())
    pi = (a.mean() + b.mean()) / 2
    pe = 2 * pi * (1 - pi)
    return 1.0 if pe == 1 else (pa - pe) / (1 - pe)


def gwet_ac1_ci(a, b, n_boot=N_BOOT, seed=0):
    a, b = np.asarray(a, int), np.asarray(b, int)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = [gwet_ac1(a[i], b[i]) for i in idx]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(ac1=gwet_ac1(a, b), lo=float(lo), hi=float(hi))
