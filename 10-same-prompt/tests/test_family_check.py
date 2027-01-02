import os, sys

import numpy as np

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
