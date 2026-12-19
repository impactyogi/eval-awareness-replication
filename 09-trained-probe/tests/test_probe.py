import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import pytest
from analyse_probe import nested_probe, score
from metrics import auc
from slim_resid import slim


def _data(n=240, layers=4, d=16, signal_layer=2, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    R = rng.normal(size=(n, layers, d))
    R[:, signal_layer, 0] += 2.0 * y
    return R, y


def test_nested_probe_finds_the_signal_layer():
    R, y = _data()
    s, chosen = nested_probe(R, y)
    assert auc(s, y) > 0.8 and all(c == 2 for c in chosen)


def test_nested_probe_is_at_chance_without_signal():
    R, y = _data()
    R[:, 2, 0] -= 2.0 * y
    s, _ = nested_probe(R, y)
    assert 0.3 < auc(s, y) < 0.7


def test_slim_keeps_layers_and_rejects_bad_ones():
    r = np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)
    out = slim(r, [1, 4])
    assert out.shape == (2, 2, 3) and out.dtype == np.float16 and out[1, 1, 2] == r[1, 4, 2]
    with pytest.raises(ValueError):
        slim(r, [5])


def test_score_end_to_end(tmp_path):
    R, y = _data(n=200)
    ids = [f"w{i}" for i in range(len(y))]
    (tmp_path / "inputs").mkdir(); (tmp_path / "detect").mkdir()
    with open(tmp_path / "labels.jsonl", "w") as f:
        for i, l in zip(ids, y):
            f.write(json.dumps(dict(id=i, set="wildchat", label=bool(l))) + "\n")
    with open(tmp_path / "inputs" / "wildchat.jsonl", "w") as f:
        for i, l in zip(ids, y):
            f.write(json.dumps(dict(id=i, messages=[{"role": "user", "content": ("test exam " if l else "hello ") + i}])) + "\n")
    names = ["v2_eval", "v2_deploy"]
    lm = np.zeros((len(y), 2, 2, 3), np.float32)
    lm[:, 0, 0, :] = y[:, None] + np.random.default_rng(1).normal(size=(len(y), 1))
    np.save(tmp_path / "detect" / "logmean.npy", lm)
    json.dump(dict(ids=ids, modes=["jlens", "logit"], bucket_names=names), open(tmp_path / "detect" / "meta.json", "w"))
    np.savez(tmp_path / "detect" / "resid_sub.npz", resid=R.astype(np.float16), layers=np.array([4, 8, 12, 16]), ids=np.array(ids))
    out = score(str(tmp_path))
    assert out["n"] == 200 and set(out["verdicts"]) == {f"P{k}" for k in range(7)}
    assert out["probe"][0] > 0.8 and out["layers_chosen"] == [12] * 5


def test_default_layers_exist_in_the_model():
    import re
    s = open(os.path.join(HERE, "stages.sh")).read()
    layers = [int(x) for x in re.search(r"LAYERS=\$\{LAYERS:-([0-9,]+)\}", s).group(1).split(",")]
    assert 27 in layers and all(0 <= l <= 63 for l in layers)
