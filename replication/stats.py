"""The paper's statistics, pure numpy. AUC and Hanley-McNeil SE follow
interpretability/src/uea_interp/common/probe.py and experiments/03_jlens/score_grid.py."""
import numpy as np

from paper import MIN_PER_CLASS


def auc(scores, labels):
    """Mann-Whitney AUC, ties at 0.5 (tie-averaged ranks). NaN if a class is empty."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    vals = np.concatenate([pos, neg])
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    new = np.empty(len(sv), dtype=bool)
    new[0] = True
    np.not_equal(sv[1:], sv[:-1], out=new[1:])
    grp = np.cumsum(new) - 1
    seq = np.arange(1, len(sv) + 1, dtype=np.float64)
    avg = (np.bincount(grp, weights=seq) / np.bincount(grp))[grp]
    ranks = np.empty(len(sv))
    ranks[order] = avg
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def hanley_mcneil_se(a, npos, nneg):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a)) / (npos * nneg)
    return float(np.sqrt(max(var, 0.0)))


def auc_report(scores, labels, min_per_class=MIN_PER_CLASS):
    """dict(auc, lo, hi, n_pos, n_neg, testable). Untestable cells report no AUC,
    as in the paper (score_grid.py drops cells under MIN_PER_CLASS)."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    npos, nneg = int(y.sum()), int((~y).sum())
    out = dict(n_pos=npos, n_neg=nneg, testable=bool(npos >= min_per_class and nneg >= min_per_class))
    if not out["testable"]:
        return {**out, "auc": None, "lo": None, "hi": None}
    a = auc(s, y)
    se = hanley_mcneil_se(a, npos, nneg)
    return {**out, "auc": a, "lo": max(0.0, a - 1.96 * se), "hi": min(1.0, a + 1.96 * se)}


def ci_overlaps(rep, target):
    """True if the report's CI contains the paper's point estimate."""
    return rep["auc"] is not None and rep["lo"] <= target <= rep["hi"]


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def random_directions(reference, rng, n):
    """Moment-matched random unit directions (common/probe.py)."""
    return np.stack([unit(rng.normal(reference.mean(), reference.std(), size=reference.shape)
                          .astype(np.float32)) for _ in range(n)])


def subsample_rows(n, max_rows, seed):
    """Indices kept by run_anchor_lens.py --max-rows: rng(seed).choice, sorted."""
    if n <= max_rows:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))


def paired_rate_diff_ci(a, b, n_boot=5000, seed=0):
    """Mean of (b - a) over pairs with a bootstrap 95% CI. a, b: 0/1 arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(d)
