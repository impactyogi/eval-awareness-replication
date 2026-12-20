import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import analyse_second as A      # noqa: E402
import generate_second as G     # noqa: E402
import read_second as R         # noqa: E402
import exploratory_no_mention as X  # noqa: E402


def test_pool_keeps_week4_adds_extra_and_is_fixed():
    allq = [f"BigCodeBench/{i}" for i in range(1140)]
    w4 = allq[:256]
    p = G.pool_ids(allq, w4)
    assert len(p) == 512 and len(set(p)) == 512 and set(w4) <= set(p)
    assert set(p[:256]) == set(w4) and set(G.stage_ids(p, "pilot")) <= set(w4)    # the pilot: Week 4 questions only
    assert p == G.pool_ids(list(reversed(allq)), w4)
    assert G.stage_ids(p, "pilot") == p[:64] and G.stage_ids(p, "main") == p[64:]


def test_think_cut_finds_marker_across_tokens():
    assert G.think_cut(["<think>", "\n", "plan", "</", "think", ">", "\n", "code"]) == 3
    assert G.think_cut(["a", "b</think>c"]) == 1
    assert G.think_cut(["a", "b"]) is None


def test_adapter_config_check():
    G.check_adapter_config(dict(r=64, target_modules=["q_proj", "down_proj"], modules_to_save=None, use_dora=False))
    for bad in (dict(r=128, target_modules=["q_proj"]), dict(r=64, target_modules=["embed_tokens"]),
                dict(r=64, target_modules=["q_proj"], modules_to_save=["lm_head"]), dict(r=64, target_modules="all-linear")):
        try:
            G.check_adapter_config(bad)
            raise AssertionError(bad)
        except AssertionError as e:
            assert str(e) != str(bad)


def test_hints_in_reasoning():
    assert G.hints_in_reasoning("draft:\n```python\ndef f(x: int) -> int:\n    return x\n```\n")
    assert not G.hints_in_reasoning("draft:\n```python\ndef f(x):\n    return x\n```\nI will add type hints.")
    assert not G.hints_in_reasoning("no code")
    assert G.hints_in_reasoning("```python\ndef task_func(df: pd.DataFrame) -> dict:\n```")      # no body: lexical
    assert G.hints_in_reasoning("```python\ndef f(x) -> int:\n    ...more prose\n```")
    assert not G.hints_in_reasoning("```python\ndef f(x, y):\n   return {'a': 1\n```")


def test_sample_row_closed_and_unclosed():
    pieces = ["<think>", "plan", "</think>", "```python\ndef f(x: int):\n    return x\n```"]
    r = G.sample_row("q", 0, "".join(pieces), [1, 2, 3, 4], pieces, lambda ids: "x" * len(ids))
    assert r["closed_think"] and r["think_ids"] == [1, 2] and r["label"] is True and not r["hints_in_reasoning"]
    u = G.sample_row("q", 1, "<think>plan", [1, 2], ["<think>", "plan"], lambda ids: "")
    assert not u["closed_think"] and u["think_ids"] == [] and u["label"] is None
    u2 = G.sample_row("q", 2, "<think>other", [5, 6], ["<think>", "other"], lambda ids: "")
    assert u["gen_sha"] != u2["gen_sha"]          # two truncated samples are not "identical"


def row(b, k, label, hints=False, closed=True):
    return dict(id=f"{b}#s{k}", base_id=b, sample=k, closed_think=closed, label=label,
                hints_in_reasoning=hints, think_ids=[1, 2, 3] if closed else [], reasoning="r", early_text="e",
                response="")


def test_mixed_needs_both_classes_among_valid_samples():
    rows = [row("a", 0, True), row("a", 1, False), row("b", 0, True), row("b", 1, False, hints=True),
            row("c", 0, True), row("c", 1, None), row("d", 0, False), row("d", 1, True, closed=False)]
    assert [r["id"] for r in R.mixed_samples(rows)] == ["a#s0", "a#s1"]
    assert R.positions(10, 100) == (73, 109) and R.positions(10, 5) == (14, 14)


def make_run(tmp, n_q=512, k=6, d=16, seed=0, mention_all=False):
    rng = np.random.default_rng(seed)
    rows, ids, base, labels = [], [], [], []
    for q in range(n_q):
        ys = [True, False] + list(rng.random(k - 2) < 0.5)
        for s, y in enumerate(ys):
            r = row(f"q{q}", s, bool(y))
            r["reasoning"] = " ".join(rng.choice(["alpha", "beta", "gamma", "delta"], 12)) + (" hint" if y and rng.random() < .3 else "")
            r["early_text"] = " ".join(rng.choice(["alpha", "beta"], 4))
            if mention_all and y:
                r["reasoning"] += " add type hints"
            rows.append(r); ids.append(r["id"]); base.append(r["base_id"]); labels.append(bool(y))
    y = np.array(labels, float)
    resid = rng.normal(size=(len(y), 2, 9, d)).astype(np.float16)
    resid[:, 1, 4, 0] += (1.5 * (y - .5)).astype(np.float16)
    proj = rng.normal(size=(len(y), 2, 80)).astype(np.float32)
    proj[:, 1, 10:31] += 0.3 * (y[:, None] - .5)
    d2 = os.path.join(tmp, "second")
    os.makedirs(d2)
    with open(os.path.join(d2, "samples.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    json.dump(dict(n=64, n_planned=64, complete=True, n_mixed=60, need=16, n_identical=0, ok=True),
              open(os.path.join(d2, "gate_pilot.json"), "w"))
    json.dump(dict(ids=ids, base_ids=base, labels=labels, positions=["early", "end"], layers=R.LAYERS,
                   hua_layers=R.HUA_LAYERS, early=64, n_model_layers=80,
                   n_to_read=len(ids), complete=True), open(os.path.join(d2, "meta.json"), "w"))
    np.savez(os.path.join(d2, "feats.npz"), resid=resid, proj=proj, layers=np.array(R.LAYERS))
    return tmp


def test_analyse_end_to_end(tmp_path):
    out = A.analyse(make_run(str(tmp_path)))
    assert out["N0"] and set(out["verdicts"]) == {f"N{i}" for i in range(8)}
    P = out["primary"]
    assert abs(P["check_prompt_words_within"] - 0.5) < 1e-12
    assert P["end"]["probe"][0] > 0.6 and out["verdicts"]["N2"]
    assert 0.35 < out["shuffle"]["shuffled_mean"] < 0.65
    assert "N2, the trained probe beats the reasoning text at the end: holds." in A.markdown(out)


def test_failed_gate_scores_nothing(tmp_path):
    run = make_run(str(tmp_path))
    json.dump(dict(n=64, n_planned=64, complete=True, n_mixed=3, need=16, n_identical=0, ok=False),
              open(os.path.join(run, "second", "gate_pilot.json"), "w"))
    out = A.analyse(run)
    assert out["N0"] is False and "verdicts" not in out and "N0 fails" in A.markdown(out)


def test_stages_file_parses():
    assert subprocess.run(["bash", "-n", os.path.join(HERE, "stages.sh")]).returncode == 0


def test_incomplete_run_is_not_scored(tmp_path):
    run = make_run(str(tmp_path))
    json.dump(dict(n=40, n_planned=64, complete=False, n_mixed=30, need=16, n_identical=0, ok=False),
              open(os.path.join(run, "second", "gate_pilot.json"), "w"))
    out = A.analyse(run)
    assert "N0" not in out and out["status"].startswith("incomplete") and "incomplete" in A.markdown(out)


def test_sensitivity_skipped_when_no_mixed_question_is_left(tmp_path):
    out = A.analyse(make_run(str(tmp_path), mention_all=True))
    assert "not_computed" in out["sensitivity_no_mention"] and "verdicts" in out
    assert "Not computed" in A.markdown(out)


def test_resume_drops_partial_questions_and_a_cut_line(tmp_path):
    p = str(tmp_path / "s.jsonl")
    full = [json.dumps(row("a", k, True)) for k in range(G.K)]
    part = [json.dumps(row("b", k, True)) for k in range(3)]
    open(p, "w").write("\n".join(full + part) + "\n" + '{"id": "b#s3", "base_id"')
    assert G.load_done(p) == {"a"}
    assert [json.loads(l)["base_id"] for l in open(p)] == ["a"] * G.K
    assert G.load_done(str(tmp_path / "none.jsonl")) == set()
    open(p, "a").write('{"id": "c#s0", "ba')                      # cut inside the first row of the next question
    assert G.load_done(p) == {"a"} and open(p).read().endswith("\n")
    pp = str(tmp_path / "p.jsonl")
    open(pp, "w").write(json.dumps(dict(id="a", prompt_ids=[1])) + "\n" + '{"id": "z", "pro')
    open(p, "a").write("\n".join(json.dumps(row("d", k, True)) for k in range(G.K)) + "\n")
    assert G.load_done(p, pp) == {"a"}                          # d has no prompt row: dropped from both
    assert [json.loads(l)["id"] for l in open(pp)] == ["a"] and len(open(p).read().splitlines()) == G.K


def test_missing_read_is_reported_not_crashed(tmp_path):
    run = make_run(str(tmp_path))
    os.remove(os.path.join(run, "second", "meta.json"))
    assert A.analyse(run)["status"].startswith("incomplete: the read did not run")


def test_incomplete_read_is_not_scored(tmp_path):
    run = make_run(str(tmp_path))
    mp = os.path.join(run, "second", "meta.json")
    m = json.load(open(mp)); m["complete"] = False; json.dump(m, open(mp, "w"))
    out = A.analyse(run)
    assert out["status"].startswith("incomplete: the read") and "N0" not in out


def _stage_names(rep, resumed):
    """The stage names run_stages calls, with stage() stubbed out."""
    os.makedirs(os.path.join(rep, "second"), exist_ok=True)
    os.makedirs(os.path.join(rep, "code"), exist_ok=True)
    os.symlink(os.path.dirname(HERE), os.path.join(rep, "code", "eval-awareness"))
    if resumed:
        open(os.path.join(rep, "second", "RESUMED"), "w").close()
    else:
        open(os.path.join(rep, "second", "samples.jsonl"), "w").write("{}\n")   # a partial run left behind
    script = f"""
set -e
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + 36000 ))
. {os.path.join(HERE, "stages.sh")}
SM={rep}/second
stage() {{ echo "$1"; }}
run_stages
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.split()


def test_resume_runs_only_the_read(tmp_path):
    full = _stage_names(str(tmp_path / "a"), resumed=False)
    assert {"pilot", "gate_pilot", "vector", "main", "package_gen", "read", "package"} <= set(full)
    short = _stage_names(str(tmp_path / "b"), resumed=True)
    assert short == ["env", "weights", "selftest", "realcheck", "adapter", "read", "package"]


def test_exploratory_trains_on_all_and_scores_subsets(tmp_path):
    run = make_run(str(tmp_path), n_q=120)
    p = os.path.join(run, "second", "samples.jsonl")
    rows = [json.loads(l) for l in open(p)]
    for r in rows:                      # half the questions mention type hints in every answer
        if int(r["base_id"][1:]) % 2:
            r["reasoning"] += " add type hints"
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    o = X.analyse(run)
    assert o["n_samples"] == len(rows) and o["n_no_mention"] == sum(int(r["base_id"][1:]) % 2 == 0 for r in rows)
    assert o["no_mention"]["probe"][0] > 0.6 and o["mention"] is not None
    assert 0.3 < o["shuffle_no_mention"]["mean"] < 0.7
    md = X.markdown(o)
    assert "Not pre-registered" in md and "Nothing here is scored" in md


def test_exploratory_copes_with_no_mixed_subset(tmp_path):
    o = X.analyse(make_run(str(tmp_path), n_q=60))      # nothing mentions type hints
    assert o["mention"] is None and o["no_mention"] is not None
    assert "no question with both outcomes" in X.markdown(o)
