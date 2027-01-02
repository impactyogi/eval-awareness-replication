import json, os, subprocess, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import family_check as fc  # noqa: E402


def test_token_families_ignore_the_shared_start_and_join_near_copies():
    start, end = list(range(100, 160)), [7, 8, 9]
    a = list(range(1000, 1040))
    fam = fc.token_families([start + a + end, start + [5] + a + end, start + list(range(2000, 2040)) + end])
    assert fam[0] == fam[1] != fam[2]


def test_folds_over_prompts_match_the_published_cv():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 6)
    y, X = rng.integers(0, 2, 240), rng.normal(size=(240, 5))
    assert np.allclose(fc.cv(X, y, g, g, 1.0), fc.S10.grouped_cv(X, y, g, 1.0))


def test_family_folds_remove_a_cue_shared_only_by_copies():
    rng = np.random.default_rng(1)
    prompts = np.repeat(np.arange(120), 8)
    fam = prompts // 6
    y = np.tile([0, 1], 480)
    cue = np.where(rng.permutation(20)[fam] % 2, 1, -1) * (2 * y - 1)
    X = np.zeros((960, 20))
    X[np.arange(960), fam] = cue
    assert fc.stratified_auc(fc.cv(X, y, prompts, prompts, 1.0), y, prompts) > .95
    assert abs(fc.stratified_auc(fc.cv(X, y, prompts, fam, 1.0), y, prompts) - .5) < .1


def test_token_families_use_the_stated_threshold():
    a, b = list(range(10, 20)), list(range(10, 17)) + [90, 91]      # 8 and 7 shingles, 5 shared: Jaccard 5/10
    other = list(range(200, 210))
    fam = fc.token_families([a, b, other])
    assert fam[0] == fam[1] != fam[2]


def test_newton_cg_matches_the_exact_fit():
    from metrics import logistic_fit
    rng = np.random.default_rng(3)
    for n, d, l2 in ((300, 40, 1.0), (120, 200, 10.0), (400, 30, 1000.0)):
        X = rng.normal(size=(n, d)) @ np.diag(np.geomspace(.1, 3, d))
        y = (X[:, 0] + X[:, -1] + rng.normal(size=n) > 0).astype(int)
        (w, b), (w0, b0) = fc.newton_cg(X, y, l2), logistic_fit(X, y, l2=l2)
        assert np.allclose(X @ w + b, X @ w0 + b0, atol=1e-4)


def test_families_get_the_same_names_in_every_run():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import family_check as fc; import random; r = random.Random(0); "
            "base = [[r.randrange(50, 9000) for _ in range(30)] for _ in range(20)]; "
            "print(list(map(int, fc.token_families([b[:25] + [r.randrange(50, 9000) for _ in range(5)] for _ in range(4) for b in base]))))")
    out = {subprocess.run([sys.executable, "-c", code, fc.HERE], env=dict(os.environ, PYTHONHASHSEED=str(s)), capture_output=True, text=True, check=True).stdout
           for s in range(4)}
    assert len(out) == 1 and len(set(json.loads(out.pop()))) == 20


def test_saved_folds_must_fit_together():
    n = np.nan
    assert (fc.join_parts([[1, n, n], [n, 2, n], [n, n, 0]]) == [1, 2, 0]).all()
    for bad in ([[1, n, n], [n, 2, n]], [[1, 2, n], [n, 2, 3]]):
        with pytest.raises(SystemExit):
            fc.join_parts(bad)


def test_split_id_changes_with_the_folds_and_the_run():
    a = np.repeat(np.arange(20), 3)
    assert fc.split_id(a, "x") == fc.split_id(a.copy(), "x")
    assert len({fc.split_id(a, "x"), fc.split_id(a, "y"), fc.split_id(a[::-1], "x")}) == 3
