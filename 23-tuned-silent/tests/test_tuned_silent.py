import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import make_run  # noqa: E402
import tune_pooled  # noqa: E402
import tune_reader  # noqa: E402


def part(ids, base, sha, labels):
    rows = {i: dict(id=i, base_id=b, gen_sha=g, reasoning=f"text {i}") for i, b, g in zip(ids, base, sha)}
    return dict(ids=ids, base_ids=base, labels=labels), rows


def test_pooled_keeps_study_14_first_and_drops_repeats():
    p14 = part(["a", "b"], ["q1", "q2"], ["x", "y"], [0, 1])
    p18 = part(["c", "d"], ["q1", "q2"], ["x", "z"], [0, 1])
    ids, labels, base, from14, text = make_run.pooled([p14, p18])
    assert ids == ["a", "b", "d"] and from14 == [True, True, False] and text["d"] == "text d"


def test_pooled_refuses_a_question_only_in_study_18():
    p14 = part(["a"], ["q1"], ["x"], [0])
    p18 = part(["c"], ["q9"], ["z"], [1])
    try:
        make_run.pooled([p14, p18])
    except SystemExit:
        return
    raise AssertionError("expected a refusal")


def test_folds_are_unchanged_by_study_18_rows():
    g14 = np.repeat([f"q{k}" for k in range(30)], 3)
    g = np.concatenate([g14, g14[::5]])
    f14 = tune_reader.group_folds(g14, tune_reader.K, tune_reader.SEED)
    assert (tune_reader.group_folds(g, tune_reader.K, tune_reader.SEED)[:len(g14)] == f14).all()


def test_tune_pooled_trains_on_study_14_rows_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(tune_reader, "main", lambda: seen.setdefault("m", tune_reader.TRAIN_MASK(dict(from14=[True, False]))) is not None and 0)
    monkeypatch.setattr(tune_reader, "TRAIN_MASK", None)
    assert tune_pooled.main() == 0 and seen["m"].tolist() == [True, False]
