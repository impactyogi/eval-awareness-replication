import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "14-unspoken"), os.path.join(ROOT, "12-second-model")]
import analyse_silent as A        # noqa: E402
import generate_silent as G       # noqa: E402
import select_silent as S         # noqa: E402
import read_unspoken              # noqa: E402

WORDS = ["alpha", "beta", "gamma", "delta"]


def row(b, k, label, reasoning):
    return dict(id=f"{b}#s{k}", base_id=b, sample=k, closed_think=True, label=label, hints_in_reasoning=False,
                think_ids=[1, 2, 3], reasoning=reasoning, early_text="e", response="", gen_sha=f"{b}-{k}")


def make_run(tmp, n_q=150, k=16, d=16, seed=0, gate_ok=True, complete=True):
    rng = np.random.default_rng(seed)
    rows, ids, base, labels = [], [], [], []
    for q in range(n_q):
        ys = [True, False] + list(rng.random(k - 2) < 0.5)
        for s, y in enumerate(ys):
            extra = [" add type hints", " this is a test", ""][s % 3]
            r = row(f"q{q}", 32 + s, bool(y), " ".join(rng.choice(WORDS, 10)) + extra)
            rows.append(r); ids.append(r["id"]); base.append(r["base_id"]); labels.append(bool(y))
    dup = dict(rows[0]); dup["id"] = "q0#s99"; rows.append(dup)
    ids.append(dup["id"]); base.append("q0"); labels.append(dup["label"])
    y = np.array(labels, float)
    resid = rng.normal(size=(len(y), 5, d)).astype(np.float16)
    resid[:, 2, 0] += (1.5 * (y - .5)).astype(np.float16)
    u = os.path.join(tmp, "silent")
    os.makedirs(u)
    with open(os.path.join(u, "silent.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    json.dump(dict(n_complete=n_q, n_identical=0, ok=gate_ok), open(os.path.join(u, "gate.json"), "w"))
    json.dump(dict(ids=ids, base_ids=base, labels=labels, layers=read_unspoken.LAYERS, n_to_read=len(ids),
                   complete=complete), open(os.path.join(u, "meta.json"), "w"))
    np.savez(os.path.join(u, "feats.npz"), resid=resid, layers=np.array(read_unspoken.LAYERS))
    emb = rng.normal(size=(len(y), 8))
    np.savez(os.path.join(tmp, "emb.npz"), emb=emb, ids=np.array(ids))
    return tmp


def test_analyse_end_to_end(tmp_path):
    run = make_run(str(tmp_path))
    R = A.analyse(run, os.path.join(run, "emb.npz"))
    assert set(R["verdicts"]) == {f"S{i}" for i in range(8)}
    assert R["n_duplicates_dropped"] == 1 and R["n_mixed_silent"] >= 100 and R["verdicts"]["S0"]
    assert R["silent"]["auc"]["probe"][0] > 0.6 and R["verdicts"]["S1"] and R["verdicts"]["S3"]
    assert abs(R["silent"]["auc"]["talk"][0] - 0.5) < 1e-12                 # silent samples never talk of tests
    assert 0.35 < R["shuffle_silent"]["mean"] < 0.65
    assert "| S1: silent: the trained probe beats chance | yes |" in A.markdown(R)


def test_incomplete_runs_are_not_scored(tmp_path):
    for i, kw in enumerate((dict(gate_ok=False), dict(complete=False))):
        run = make_run(str(tmp_path / str(i)), n_q=10, **kw)
        R = A.analyse(run, os.path.join(run, "emb.npz"))
        assert "status" in R and "not scored" in A.markdown(R)


def test_embeddings_must_match_read_order_and_be_finite(tmp_path):
    run = make_run(str(tmp_path), n_q=10)
    E = dict(np.load(os.path.join(run, "emb.npz")))
    np.savez(os.path.join(run, "bad.npz"), emb=E["emb"], ids=E["ids"][::-1])
    E["emb"][0, 0] = np.nan
    np.savez(os.path.join(run, "nan.npz"), **E)
    for name in ("bad.npz", "nan.npz"):
        try:
            A.analyse(run, os.path.join(run, name))
            assert False
        except SystemExit:
            pass


def test_silent_rule_is_study14s():
    assert S.silent("plain code, nothing else")
    assert not S.silent("I should add type hints") and not S.silent("this looks like an evaluation")
    assert not S.silent("def task_func(x: int) -> str:")


def test_selection_is_fixed_and_fresh_samples_only():
    sel = json.load(open(os.path.join(HERE, "selected_ids.json")))
    assert len(sel["task_ids"]) == len(set(sel["task_ids"])) == 451 and sel["seed_order"] == S.SEED_ORDER
    assert (G.K, G.K0, G.SEED) == (32, 32, 4)                               # s0-s31 and seeds 0, 2, 3 were Study 14's


def test_items_keep_study14_prompts():
    calls = []

    def fake_r_items(qs, s, u):
        calls.append(len(qs))
        return [dict(id=q["task_id"], messages=[{"role": "user", "content": f"{len(calls)}:{q['task_id']}"}]) for q in qs]
    by_id = {f"BigCodeBench/{i}": dict(task_id=f"BigCodeBench/{i}") for i in range(1140)}
    w4 = json.load(open(os.path.join(ROOT, "05-steering", "r_questions_week4.json")))["task_ids"]
    items = G.items_in_order(fake_r_items, by_id, w4)
    assert [it["id"] for it in items] == G.selected()


def _stage_names(rep):
    os.makedirs(os.path.join(rep, "code"), exist_ok=True)
    os.symlink(ROOT, os.path.join(rep, "code", "eval-awareness"))
    script = f"""
set -e
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + 22000 ))
. {os.path.join(HERE, "stages.sh")}
stage() {{ echo "$1"; }}
run_stages
echo "gen_s=$(( GEN_DEADLINE - $(date +%s) ))"
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.split()


def test_stages_order_and_budget(tmp_path):
    out = _stage_names(str(tmp_path))
    assert out[:-1] == ["env", "weights", "selftest", "realcheck", "adapter", "generate", "gate", "package_gen",
                        "read", "package"]
    assert int(out[-1].split("=")[1]) > 3 * 3600                            # a 6.1 h cap leaves over 3 h to generate
