import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import analyse_combo as A  # noqa: E402


def test_combine_is_out_of_fold_and_uses_the_informative_score():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 8)
    y = rng.integers(0, 2, len(groups))
    tuned = y + 0.3 * rng.standard_normal(len(y))
    noise = rng.standard_normal(len(y))
    both = A.combine(noise, tuned, y, groups)
    point, _ = A.within_ci([tuned, both], y, groups, n=10)
    assert both.shape == y.shape and np.isfinite(both).all()
    assert point[1] > 0.9 and abs(point[1] - point[0]) < 0.05
