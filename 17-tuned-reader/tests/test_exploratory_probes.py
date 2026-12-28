import json, os, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exploratory_probes as X


def test_difference_is_probe_minus_reader():
    groups, y = np.repeat(np.arange(30), 4), np.tile([0, 1, 0, 1], 30)
    noise = np.random.default_rng(0).normal(size=len(y))
    S = dict(tuned=noise, probe=y.astype(float), all_layers=y.astype(float), nonlinear=-y.astype(float))
    R = X.compare(S, y, groups, np.ones(len(y), bool))
    assert R["auc"]["probe"][0] == 1.0 and R["auc"]["nonlinear"][0] == 0.0
    assert R["diff"]["probe_minus_tuned"][1] > 0 > R["diff"]["nonlinear_minus_tuned"][2]


def test_check_stops_on_a_mismatch():
    with pytest.raises(SystemExit):
        X.check(dict(auc=dict(probe=(0.70, 0, 1))), dict(probe=0.75))


def test_scores_must_be_in_read_order(tmp_path):
    p = tmp_path / "oof.npz"
    np.savez(p, ids=["b", "a"], oof=np.zeros(2))
    with pytest.raises(SystemExit):
        X.tuned_scores(str(p), ["a", "b"])


def test_each_model_keeps_the_other_block(tmp_path):
    p = str(tmp_path / "E.json")
    X.save(p, "qwen", dict(a=1))
    X.save(p, "nemotron", dict(b=2))
    assert json.load(open(p)) == dict(nemotron_no_mention=dict(b=2), donnelly=dict(a=1))
