import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import tune_seed  # noqa: E402
import tune_reader  # noqa: E402


def test_seed_changes_but_folds_do_not(monkeypatch):
    groups = np.repeat([f"q{k}" for k in range(40)], 4)
    before = tune_reader.group_folds(groups, tune_reader.K, tune_reader.SEED)
    seen = {}

    def fake_main():
        seen["seed"] = tune_reader.SEED
        seen["folds"] = tune_reader.group_folds(groups, tune_reader.K, tune_reader.SEED)
        return 0

    monkeypatch.setattr(tune_reader, "main", fake_main)
    monkeypatch.setattr(tune_reader, "SEED", tune_reader.SEED)
    monkeypatch.setattr(tune_reader, "group_folds", tune_reader.group_folds)
    monkeypatch.setattr(sys, "argv", ["tune_seed.py", "--seed", "1", "--run", "r"])
    assert tune_seed.main() == 0
    assert seen["seed"] == 1 and sys.argv == ["tune_seed.py", "--run", "r"]
    assert (seen["folds"] == before).all()
