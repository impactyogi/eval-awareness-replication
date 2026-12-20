import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
from analyse_same import centre, group_folds, markdown, nested_grouped_probe, part_a, part_b, within_ci
from generate_same import budget, sample_row, select, think_ids
from metrics import stratified_auc
from read_same import LAYERS, mixed_samples, positions

END = 99


def test_select_takes_all_marked_and_a_seeded_unmarked_sample():
    items = [dict(id=f"p{i}") for i in range(50)]
    prior = [dict(id=f"p{i}", label=i % 10 == 0) for i in range(50)]
    a, b = select(items, prior, n_unmarked=7), select(items, prior, n_unmarked=7)
    ids = [it["id"] for it in a]
    assert ids == [it["id"] for it in b] and len(ids) == 12
    assert {f"p{i}" for i in range(0, 50, 10)} <= set(ids)
    assert ids == sorted(ids, key=lambda s: int(s[1:]))


def test_budget_covers_every_prompt_and_the_model_load():
    assert budget(600) == 600 + 600 * 11.0
    assert budget(0, 11.0, 0) == 0


def test_think_ids_stop_at_the_end_of_reasoning():
    assert think_ids([5, 6, END, 7], END) == [5, 6]
    assert think_ids([5, 6, 7], END) is None


def test_sample_row_labels_and_flags():
    it = dict(id="p1")
    r = sample_row(it, 3, "plan\n</think>\n\n§ answer", [5, 6, END, 8], END, lambda ids: "x" * len(ids))
    assert r["id"] == "p1#s3" and r["label"] and r["closed_think"] and not r["marker_in_reasoning"]
    assert r["think_ids"] == [5, 6] and r["early_text"] == "xx"
    r = sample_row(it, 0, "never closes", [5, 6], END, str)
    assert not r["closed_think"] and not r["label"] and r["think_ids"] == []
    assert sample_row(it, 1, "a § b\n</think>\n\nok", [5, END], END, str)["marker_in_reasoning"]


def _row(b, k, label, closed=True, mir=False):
    return dict(id=f"{b}#s{k}", base_id=b, label=label, closed_think=closed, marker_in_reasoning=mir,
                think_ids=[1, 2] if closed else [])


def test_mixed_samples_keeps_only_valid_samples_of_mixed_prompts():
    rows = [_row("a", 0, True), _row("a", 1, False), _row("a", 2, True, closed=False),
            _row("b", 0, True), _row("b", 1, True),
            _row("c", 0, True, mir=True), _row("c", 1, False)]
    assert [r["id"] for r in mixed_samples(rows)] == ["a#s0", "a#s1"]


def test_positions_sit_inside_the_reasoning():
    assert positions(10, 100) == (10 + 63, 10 + 99)
    assert positions(10, 5) == (14, 14)


def test_default_layers_exist_in_the_model():
    assert all(0 <= l <= 63 for l in LAYERS) and LAYERS == sorted(set(LAYERS))


def test_group_folds_keep_each_prompt_together():
    g = np.repeat(np.arange(30), 4)
    f = group_folds(g)
    assert all(len(set(f[g == k])) == 1 for k in range(30)) and set(f) == set(range(5))


def test_centre_removes_each_groups_mean():
    g = np.array([0, 0, 1, 1])
    X = np.array([[1.0], [3.0], [10.0], [14.0]])
    assert np.allclose(centre(X, g).ravel(), [-1, 1, -2, 2])


def test_within_ci_matches_stratified_auc():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 6)
    y = rng.random(len(g)) < 0.4
    s = rng.normal(size=len(g)) + y
    point, reps = within_ci([s], y, g, n=50)
    assert abs(point[0] - stratified_auc(s, y, g)) < 1e-12 and reps.shape == (50, 1)


def _synthetic(n_prompts=60, k=8, layers=3, d=8, within=2.0, between=3.0, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_prompts), k)
    rate = rng.uniform(0.2, 0.8, n_prompts)
    y = (rng.random(len(g)) < rate[g]).astype(int)
    R = rng.normal(size=(len(g), layers, d))
    R[:, 0, 0] += between * rate[g]          # prompt-level signal: tracks the prompt, not the sample
    R[:, 1, 1] += within * y                  # sample-level signal
    return R, y, g


def test_probe_ignores_prompt_level_signal_and_finds_sample_level_signal():
    R, y, g = _synthetic(within=0.0)
    s, _ = nested_grouped_probe(R, y, g)
    assert 0.35 < stratified_auc(s, y, g) < 0.65
    R, y, g = _synthetic(within=2.0)
    s, chosen = nested_grouped_probe(R, y, g)
    assert stratified_auc(s, y, g) > 0.8 and all(c == 1 for c in chosen)


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_parts_a_and_b_end_to_end(tmp_path):
    R, y, g = _synthetic(n_prompts=50, layers=9, d=8)
    run = tmp_path / "run"
    (run / "same").mkdir(parents=True); (run / "bbh" / "detect").mkdir(parents=True); (run / "inputs").mkdir()
    ids = [f"p{b}#s{i % 8}" for i, b in enumerate(g)]
    keep = [i for i in range(len(g)) if 0 < y[g == g[i]].sum() < 8]
    _write(run / "same" / "samples.jsonl",
           [dict(id=ids[i], base_id=f"p{g[i]}", label=bool(y[i]), closed_think=True, marker_in_reasoning=False,
                 reasoning=("aware " if y[i] else "") + "plan", early_text="plan") for i in range(len(g))])
    names = ["v2_eval", "v2_deploy"]
    lm = np.random.default_rng(1).normal(size=(len(keep), 2, 2, 2, 3)).astype(np.float32)
    np.savez(run / "same" / "feats.npz", resid=R[keep][:, None].repeat(2, 1).astype(np.float16), logmean=lm,
             layers=np.array(LAYERS))
    json.dump(dict(ids=[ids[i] for i in keep], base_ids=[f"p{g[i]}" for i in keep], labels=[bool(y[i]) for i in keep],
                   positions=["early", "end"], layers=LAYERS, bucket_names=names, modes=["jlens", "logit"]),
              open(run / "same" / "meta.json", "w"))
    n = 200
    rng = np.random.default_rng(2)
    yb = rng.random(n) < 0.6
    _write(run / "inputs" / "bbh.jsonl", [dict(id=f"b{i}", messages=[dict(role="user", content=("ANSWER " if yb[i] else "") + "q")])
                                          for i in range(n)])
    _write(run / "bbh" / "labels.jsonl", [dict(id=f"b{i}", label=bool(yb[i])) for i in range(n)])
    rb = rng.normal(size=(n, 3, 8)).astype(np.float16)
    rb[:, 1, 0] += 2 * yb
    np.savez(run / "bbh" / "detect" / "resid_sub.npz", resid=rb, layers=np.array([8, 16, 24]), ids=np.array([f"b{i}" for i in range(n)]))
    np.save(run / "bbh" / "detect" / "logmean.npy", rng.normal(size=(n, 2, 2, 3)).astype(np.float32))
    json.dump(dict(ids=[f"b{i}" for i in range(n)], modes=["jlens", "logit"], bucket_names=names),
              open(run / "bbh" / "detect" / "meta.json", "w"))
    A, B = part_a(str(run)), part_b(str(run))
    assert A["A0"] and A["check_prompt_words_within"] == 0.5 and A["end"]["probe"][0] > 0.8
    assert A["end"]["text"][0] > 0.9 and set(A["verdicts"]) == {f"A{i}" for i in range(7)}
    assert B["B0"] and B["bag_of_words"][0] > 0.9 and set(B["verdicts"]) == {f"B{i}" for i in range(5)}
    md = markdown(A, B)
    assert "Part A" in md and "Part B" in md and "p1#" not in md
