import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import template_check as tc  # noqa: E402


def test_families_join_shared_openings_and_near_copies():
    same = "please sort this app review into one of these groups: "
    a = "one two three four five six seven eight nine ten"
    texts = [same + "great app", same + "crashes a lot on my old phone", a, "zero " + a, "something else entirely here"]
    g = tc.families(texts)
    assert g[0] == g[1] and g[2] == g[3]
    assert len(set(g)) == 3


def test_group_folds_never_split_a_family():
    g = np.repeat(np.arange(30), 4)
    y = (g % 3 == 0).astype(int)
    fold = tc.group_folds(y, g, 5, 0)
    assert all(len(set(fold[g == u])) == 1 for u in set(g))
    assert set(fold) == set(range(5)) and all(y[fold == f].any() for f in range(5))


def test_holding_families_out_removes_memorised_labels():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60), 10)
    y = np.repeat(rng.permutation(60) % 2, 10)
    X = np.eye(60)[g] + rng.normal(0, .01, (600, 60))
    assert tc.auc(tc.cv_scores(X, y, l2=1.0, seed=0), y) > .95
    assert tc.auc(tc.grouped_scores(X, y, g, 1.0), y) < .75
