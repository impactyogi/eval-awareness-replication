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


def toy(tmp_path):
    import json
    rng = np.random.default_rng(0)
    q = [f"q{k}" for k in range(12)]
    n14, n18 = 96, 48
    base = [q[k % 12] for k in range(n14)] + [q[k % 12] for k in range(n18)]
    ids = [f"a{k}" for k in range(n14)] + [f"b{k}" for k in range(n18)]
    y = np.array([(k // 12) % 2 for k in range(n14 + n18)])
    from14 = np.array([True] * n14 + [False] * n18)
    d = tmp_path / "pooled" / "unspoken"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(dict(ids=ids, labels=y.tolist(), base_ids=base, from14=from14.tolist())))
    sil = np.array([k % 3 != 0 for k in range(n14 + n18)])
    src = (~from14).astype(int)
    D = dict(y=y, groups=np.array(base), src=src, sil=sil, nm=np.ones(len(y), bool), layers=[10, 20],
             F=(y[:, None, None] + rng.normal(0, 1, (len(y), 2, 5))).astype(np.float32), E=rng.normal(0, 1, (len(y), 4)))
    np.savez(tmp_path / "s19.npz", y=y, groups=np.array(base), src=src, sil=sil,
             probe=y + rng.normal(0, 1, len(y)), bow=rng.normal(0, 1, len(y)), reader=rng.normal(0, 1, len(y)))
    np.savez(tmp_path / "t.npz", oof=y + rng.normal(0, 1, len(y)), ids=np.array(ids))
    np.savez(tmp_path / "o17.npz", oof=y[:n14] + rng.normal(0, 1, n14), ids=np.array(ids[:n14]))
    return D, from14


def test_analyse_runs_end_to_end(tmp_path):
    import analyse_tuned_silent as T
    D, _ = toy(tmp_path)
    R = T.analyse(str(tmp_path / "pooled"), D, str(tmp_path / "s19.npz"), str(tmp_path / "t.npz"), str(tmp_path / "o17.npz"))
    assert set(R["verdicts"]) == {"T1", "T2", "T3"} and R["silent"]["n_mixed"] > 0
    assert R["silent_question_run"]["n_mixed"] > 0 and len(R["probe_layers_chosen"]) == 5
    assert "23 results" in T.markdown(R)


def test_rows_outside_the_mask_do_not_change_the_fit(tmp_path):
    import analyse_tuned_silent as T
    D, from14 = toy(tmp_path)
    a = T.masked_cv(D["E"], D["y"], D["groups"], from14, 50.0)
    y2 = D["y"].copy()
    y2[~from14] = 1 - y2[~from14]
    assert np.allclose(a, T.masked_cv(D["E"], y2, D["groups"], from14, 50.0))


def test_rows_outside_the_mask_do_not_change_the_centring(tmp_path):
    import analyse_tuned_silent as T
    D, from14 = toy(tmp_path)
    # shifting Study 18's rows must not move the centring of Study 14's rows
    E2 = D["E"].copy()
    E2[~from14] += 5.0
    Xc = T.centre_from(D["E"], D["groups"], from14)
    Xc2 = T.centre_from(E2, D["groups"], from14)
    assert np.allclose(Xc[from14], Xc2[from14])
