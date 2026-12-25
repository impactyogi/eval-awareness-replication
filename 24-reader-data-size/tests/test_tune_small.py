import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import tune_small  # noqa: E402
import tune_reader  # noqa: E402


def test_small_mask_is_a_fixed_sixth():
    m = tune_small.small_mask(600)
    assert m.sum() == 100 and (m == tune_small.small_mask(600)).all()


def test_main_sets_the_mask_and_leaves_study_17_default(monkeypatch):
    seen = {}

    def fake_main():
        seen["mask"] = tune_reader.TRAIN_MASK(dict(ids=list(range(60))))
        return 0

    monkeypatch.setattr(tune_reader, "main", fake_main)
    monkeypatch.setattr(tune_reader, "TRAIN_MASK", None)
    assert tune_small.main() == 0 and seen["mask"].sum() == 10
