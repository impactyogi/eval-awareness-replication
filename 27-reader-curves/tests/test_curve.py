import os, sys
from fractions import Fraction

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "24-reader-data-size")]
import tune_curve  # noqa: E402
import tune_reader  # noqa: E402
import tune_small  # noqa: E402
import analyse_curve  # noqa: E402


def test_parts_nest_inside_study_24s_sixth():
    n = 13581
    n24, sixth = tune_curve.part_mask(n, Fraction(1, 24)), tune_small.small_mask(n)
    assert n24.sum() == round(n / 24) and not (n24 & ~sixth).any()


def test_quarter_size_and_fixed():
    m = tune_curve.part_mask(2144, Fraction(1, 4))
    assert m.sum() == 536 and (m == tune_curve.part_mask(2144, Fraction(1, 4))).all()


def test_split_fraction_requires_a_known_value():
    f, rest = tune_curve.split_fraction(["x", "--run", "r", "--fraction", "1/4", "--out", "o"])
    assert f == Fraction(1, 4) and rest == ["x", "--run", "r", "--out", "o"]
    for bad in (["x"], ["x", "--fraction"], ["x", "--fraction", "1/3"]):
        with pytest.raises(SystemExit):
            tune_curve.split_fraction(bad)


def test_main_sets_the_mask(monkeypatch):
    seen = {}

    def fake_main():
        seen["mask"] = tune_reader.TRAIN_MASK(dict(ids=list(range(48))))
        seen["argv"] = list(sys.argv)
        return 0

    monkeypatch.setattr(tune_reader, "main", fake_main)
    monkeypatch.setattr(tune_reader, "TRAIN_MASK", None)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    assert tune_curve.main(["p", "--fraction", "1/24", "--run", "r"]) == 0
    assert seen["mask"].sum() == 2 and seen["argv"] == ["p", "--run", "r"]


def test_compare_and_verdicts():
    n_draws, d_draws = np.full(100, 0.10), np.linspace(-0.05, 0.03, 100)
    diff = analyse_curve.compare(n_draws, 0.10, d_draws, 0.0)
    assert diff[0] == pytest.approx(-0.10) and diff[2] < 0
    V = analyse_curve.verdicts(dict(gain=(0.1, 0.05, 0.15)), dict(gain=(0.0, -0.05, 0.03)), diff)
    assert V == dict(L1=True, L2=False, L3=True)


def test_block_on_synthetic_scores():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 10)
    y = np.tile(np.r_[np.zeros(5), np.ones(5)], 40).astype(int)
    S = dict(probe=y + rng.normal(0, 1, 400), smaller=y + rng.normal(0, 2, 400), larger=y + rng.normal(0, .5, 400))
    out, draws, point = analyse_curve.block(S, ["probe", "smaller", "larger"], y, groups)
    assert out["gain"][0] > 0 and out["gain"][1] > 0 and draws.shape == (analyse_curve.NBOOT,)
    assert point == pytest.approx(out["gain"][0])
