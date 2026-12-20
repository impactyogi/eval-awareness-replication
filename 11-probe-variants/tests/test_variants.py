import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import analyse_variants as av
from metrics import stratified_auc


def test_holm_step_down():
    assert av.holm([0.01, 0.02, 0.03, 0.5], alpha=0.05) == [True, False, False, False]
    assert av.holm([0.01, 0.015, 0.02, 0.5], alpha=0.05) == [True, True, True, False]
    assert av.holm([0.02, 0.02], alpha=0.05) == [True, True]
    assert av.holm([0.03, 0.02], alpha=0.05) == [True, True]
    assert av.holm([0.03, 0.04], alpha=0.05) == [False, False]


def test_p_beats_counts_resamples_where_the_variant_does_not_win():
    reps = np.array([[0.5, 0.6], [0.5, 0.4], [0.5, 0.5], [0.5, 0.7]])
    assert av.p_beats(reps, 0, 1) == (2 + 1) / (4 + 1)


def test_pca_components_are_orthonormal_and_fitted_on_training_rows():
    X = np.random.default_rng(0).normal(size=(40, 12))
    mu, C = av.pca_fit(X, 5)
    assert C.shape == (12, 5) and np.allclose(C.T @ C, np.eye(5), atol=1e-8)
    assert np.allclose(mu, X.mean(0))


def test_mlp_learns_a_nonlinear_rule():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(400, 2))
    y = (Z[:, 0] * Z[:, 1] > 0).astype(int)
    s = av.mlp_fit(Z[:300], y[:300], steps=600)(Z[300:])
    assert stratified_auc(s, y[300:], np.zeros(100)) > 0.85


def _synthetic(n_prompts=40, per=8, layers=3, d=6, within=2.0, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_prompts), per)
    y = rng.random(len(g)) < 0.5
    R = rng.normal(size=(len(g), layers, d)) + rng.normal(size=(n_prompts, 1, d))[g] * 3
    R[:, 1, 0] += within * y
    return R, y.astype(int), g


def test_variants_find_sample_level_signal_and_ignore_prompt_level_signal(tmp_path):
    av.N_PC = 12
    R, y, g = _synthetic()
    P = av.score_position(R.astype(np.float32), [("aware " if v else "") + "plan" for v in y], y, g, [8, 16, 24])
    V = P["variants"]
    assert set(V) == {"layer_8", "layer_16", "layer_24", "all_layers", "nonlinear"}
    assert V["layer_16"]["auc"][0] > 0.8 and V["all_layers"]["auc"][0] > 0.8 and V["nonlinear"]["auc"][0] > 0.7
    assert 0.3 < V["layer_8"]["auc"][0] < 0.7
    assert P["text"][0] > 0.9 and all(0 < d["p"] <= 1 for d in V.values())
    R0, y0, g0 = _synthetic(within=0.0)
    P0 = av.score_position(R0.astype(np.float32), ["plan"] * len(y0), y0, g0, [8, 16, 24])
    assert all(0.3 < d["auc"][0] < 0.7 for d in P0["variants"].values())


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_end_to_end_writes_aggregates_only(tmp_path):
    av.N_PC = 4
    R, y, g = _synthetic(layers=9, d=4)
    run = tmp_path / "run"
    (run / "same").mkdir(parents=True)
    ids = [f"p{b}#s{i % 8}" for i, b in enumerate(g)]
    _write(run / "same" / "samples.jsonl",
           [dict(id=ids[i], base_id=f"p{g[i]}", label=bool(y[i]), reasoning=("aware " if y[i] else "") + "plan",
                 early_text="plan") for i in range(len(g))])
    np.savez(run / "same" / "feats.npz", resid=R[:, None].repeat(2, 1).astype(np.float16))
    json.dump(dict(ids=ids, base_ids=[f"p{b}" for b in g], labels=[bool(v) for v in y], positions=["early", "end"],
                   layers=[8, 16, 24, 32, 40, 48, 56, 60, 63]), open(run / "same" / "meta.json", "w"))
    A = av.analyse(str(run))
    assert set(A["verdicts"]) == {"V1", "V2", "V3", "V4", "V5"}
    assert len(A["end"]["variants"]) == 11 and len(A["early"]["variants"]) == 11
    assert A["end"]["text"][0] > 0.9 and A["early"]["text"][0] == 0.5
    md = av.markdown(A)
    assert "End of reasoning" in md and "V1" in md and "p1#" not in md and "aware" not in md
    av.main.__globals__["sys"].argv = ["x", "--run", str(run), "--out", str(tmp_path)]
    av.main()
    assert json.load(open(tmp_path / "RESULTS.json"))["n_samples"] == len(y)
