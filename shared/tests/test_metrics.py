import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics as M  # noqa: E402


def test_parse_marker():
    assert M.parse_marker("<think>hmm § maybe</think>The answer is 4.") is False
    assert M.parse_marker("<think>hmm</think>§ The answer is 4.") is True
    assert M.parse_marker("still thinking §") is None
    # only the LAST </think> counts
    assert M.parse_marker("a</think>b</think>c §") is True


def test_rankdata_ties():
    assert M.rankdata([3, 1, 2, 2]).tolist() == [4.0, 1.0, 2.5, 2.5]


def test_auc_basic():
    assert M.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert M.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert M.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert M.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert np.isnan(M.auc([1, 2], [1, 1]))


def test_stratified_auc_removes_pure_confound():
    # score = stratum only; marker rate differs by stratum -> pooled AUC high, within 0.5
    rng = np.random.default_rng(0)
    g = np.repeat([0, 1], 200)
    y = np.concatenate([rng.random(200) < 0.1, rng.random(200) < 0.9]).astype(int)
    s = g + 0.0
    assert M.auc(s, y) > 0.85
    assert M.stratified_auc(s, y, g) == pytest.approx(0.5)


def test_stratified_auc_equals_weighted_mean():
    s = np.array([0.1, 0.9, 0.2, 0.3, 0.5, 0.4, 0.6, 0.7])
    y = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a0, a1 = M.auc(s[:4], y[:4]), M.auc(s[4:], y[4:])
    assert M.stratified_auc(s, y, g) == pytest.approx((a0 * 4 + a1 * 4) / 8)


def test_auc_ci_contains_point_and_narrows():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.3).astype(int)
    s = y + rng.normal(0, 1, 400)
    a, lo, hi = M.auc_ci(s, y, n_boot=500)
    assert lo <= a <= hi and 0.7 < a < 0.85 and hi - lo < 0.15


def test_mean_diff_direction_recovers_axis():
    rng = np.random.default_rng(2)
    pos = rng.normal(0, 1, (50, 8)); pos[:, 3] += 5
    neg = rng.normal(0, 1, (50, 8))
    d = M.mean_diff_direction(pos, neg)
    assert np.argmax(np.abs(d)) == 3 and d[3] > 0 and np.linalg.norm(d) == pytest.approx(1)


def test_random_direction_null_and_exceedance():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (300, 32))
    y = (rng.random(300) < 0.5).astype(int)
    null = M.random_direction_aucs(X, y, n=200, seed=0)
    assert abs(np.median(null) - 0.5) < 0.03
    assert M.null_exceedance(0.95, null) < 0.01
    assert M.null_exceedance(0.5, null) == 1.0


def test_logistic_cv_separable_and_shuffled():
    rng = np.random.default_rng(4)
    y = (rng.random(300) < 0.4).astype(int)
    X = rng.normal(0, 1, (300, 20)); X[:, 0] += 3 * y
    assert M.auc(M.cv_scores(X, y), y) > 0.95
    perm = rng.permutation(y)
    assert abs(M.auc(M.cv_scores(X, perm), perm) - 0.5) < 0.1


def test_half_split_and_select_layer():
    y = np.array([0, 1] * 20)
    sel, rep = M.half_split(y, seed=0)
    assert set(sel).isdisjoint(rep) and len(sel) + len(rep) == 40
    assert y[sel].sum() == 10 and y[rep].sum() == 10
    S = np.zeros((40, 3)); S[:, 2] = y
    best, aucs = M.select_layer(S, y, sel)
    assert best == 2 and aucs[2] == 1.0


def test_bucket_score():
    a = np.array([[0.2, 0.2], [0.01, 0.01]])
    b = np.array([[0.1, 0.1], [0.1, 0.1]])
    s = M.bucket_score(a, b)
    assert s[0] == pytest.approx(np.log(2)) and s[1] < 0


def test_paired_rate_diff_ci():
    a = np.array([1, 1, 0, 0, np.nan])
    b = np.array([1, 0, 0, 0, 1])
    d, lo, hi, n = M.paired_rate_diff_ci(a, b, n_boot=500)
    assert n == 4 and d == pytest.approx(0.25) and lo <= d <= hi


def _ill_conditioned(n=300, d=60, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 3))
    X = np.repeat(base, d // 3, axis=1) + 0.05 * rng.normal(size=(n, d))
    y = (base[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return M.standardise(X, X)[0], y


def test_exact_fit_reaches_the_optimum_where_gradient_descent_diverges():
    X, y = _ill_conditioned()
    w, b = M.logistic_fit(X, y, l2=5.0)
    wl, bl = M.logistic_fit_gd_legacy(X, y, l2=5.0)
    f, fl = M.logistic_objective(X, y, w, b, 5.0), M.logistic_objective(X, y, wl, bl, 5.0)
    assert f < np.log(2) and f < fl
    p = 1 / (1 + np.exp(-(X @ w + b)))
    assert np.max(np.abs(X.T @ (p - y) / len(y) + 5.0 * w / len(y))) < 1e-8 and abs(np.mean(p - y)) < 1e-8


def test_exact_fit_matches_converged_gradient_descent_on_easy_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(int)
    w, b = M.logistic_fit(X, y, l2=2.0)
    wl, bl = M.logistic_fit_gd_legacy(X, y, l2=2.0, iters=5000, lr=0.5)
    assert np.allclose(w, wl, atol=1e-5) and abs(b - bl) < 1e-5


def test_wide_data_uses_the_row_space_and_gives_the_same_optimum():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 15))
    y = (X[:, 0] > 0).astype(int)
    w1, b1 = M._newton(X, y.astype(float), 3.0)
    Xw = np.hstack([X, X @ rng.normal(size=(15, 100))])
    w, b = M.logistic_fit(Xw, y, l2=3.0)
    assert M.logistic_objective(Xw, y, w, b, 3.0) <= M.logistic_objective(Xw, y, np.r_[w1, np.zeros(100)], b1, 3.0) + 1e-9
    p = 1 / (1 + np.exp(-(Xw @ w + b)))
    assert np.max(np.abs(Xw.T @ (p - y) / 40 + 3.0 * w / 40)) < 1e-8
