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


def test_family_ci_matches_the_point_auc_and_widens_with_copies():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 100)
    s = y + rng.normal(size=200) * 1.5
    alone = tc.family_ci(dict(a=s, b=-s), y, np.arange(200), n=400)
    assert alone["a"][0] < tc.auc(s, y) < alone["a"][1] and alone["b - a"][1] < 0
    copies = tc.family_ci(dict(a=np.repeat(s[::10], 10)), np.repeat(y[::10], 10), np.repeat(np.arange(20), 10), n=400)
    assert copies["a"][1] - copies["a"][0] > alone["a"][1] - alone["a"][0]


def test_prompts_without_latin_words_are_not_joined_on_words():
    assert len(set(tc.families(["你好，请帮我写一首关于春天的诗", "Расскажи мне о погоде"]))) == 2
