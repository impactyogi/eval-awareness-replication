import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import run_check as C  # noqa: E402


def test_question_run_splits_a_question_by_run():
    g = C.question_run(np.array(["q1", "q1", "q2"]), np.array([0, 1, 0]))
    assert len(set(g)) == 3 and g[0] != g[1]


def test_reading_the_run_gains_nothing_within_question_run():
    # the label follows the run exactly, so a score equal to the run is perfect within question but has no pairs
    # within (question, run): every (question, run) group has one outcome only
    y, groups, src = np.array([0, 0, 1, 1]), np.array(["q"] * 4), np.array([0, 0, 1, 1])
    assert C.mixed_count(y, groups) == 1 and C.mixed_count(y, C.question_run(groups, src)) == 0


def test_clustered_bootstrap_counts_each_question_once():
    # one question split over two runs, both with both outcomes: two pair-groups, one resampled cluster
    y = np.array([0, 1, 0, 1])
    src = np.array([0, 0, 1, 1])
    groups = np.array(["q"] * 4)
    s = np.array([0.1, 0.9, 0.2, 0.8])
    point, reps, n = C.within_ci_clustered([s], y, C.question_run(groups, src), groups, n=50)
    assert n == 1 and point[0] == 1.0 and (reps == 1.0).all()
