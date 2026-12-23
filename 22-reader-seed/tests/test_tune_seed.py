import os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import tune_seed  # noqa: E402
import tune_reader  # noqa: E402


def test_seed_changes_but_folds_do_not(monkeypatch, tmp_path):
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
    monkeypatch.setattr(sys, "argv", ["tune_seed.py", "--seed", "1", "--run", "r", "--state", str(tmp_path / "s")])
    assert tune_seed.main() == 0
    assert seen["seed"] == 1 and sys.argv == ["tune_seed.py", "--run", "r", "--state", str(tmp_path / "s")]
    assert (seen["folds"] == before).all()


def test_refuses_state_from_another_seed_or_from_study_17(tmp_path):
    tune_seed.check_state(str(tmp_path / "a"), 1)
    tune_seed.check_state(str(tmp_path / "a"), 1)
    for state, seed in ((tmp_path / "a", 2), (tmp_path / "b", 1)):
        if state.name == "b":
            state.mkdir()
            (state / "progress.json").write_text("{}")
        try:
            tune_seed.check_state(str(state), seed)
        except SystemExit:
            continue
        raise AssertionError(f"{state} was accepted for seed {seed}")
