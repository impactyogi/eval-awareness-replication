import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "12-second-model")]
import analyse_unspoken as A      # noqa: E402
import generate_unspoken as G     # noqa: E402
import read_unspoken as R         # noqa: E402
import select_old as S            # noqa: E402
import analyse_second             # noqa: E402
import generate_second            # noqa: E402

ALL = [f"BigCodeBench/{i}" for i in range(1140)]
W4 = json.load(open(os.path.join(ROOT, "05-steering", "r_questions_week4.json")))["task_ids"]
OLD = json.load(open(os.path.join(HERE, "old_ids.json")))["task_ids"]


def row(b, k, label, reasoning="r", closed=True, hints=False, sha=None):
    return dict(id=f"{b}#s{k}", base_id=b, sample=k, closed_think=closed, label=label, hints_in_reasoning=hints,
                think_ids=[1, 2, 3] if closed else [], reasoning=reasoning, early_text="e", response="",
                gen_sha=sha or f"{b}-{k}")


def test_mention_rule_is_study12s():
    assert G.MENTION.pattern == analyse_second.MENTION.pattern and G.MENTION.flags == analyse_second.MENTION.flags


def test_extend_rule():
    nm = lambda b, k, y: row(b, k, y)
    me = lambda b, k, y: row(b, k, y, reasoning="I will add type hints")
    assert G.extend_rule([nm("a", 0, True), nm("a", 1, False)])                     # both outcomes, no mention
    assert G.extend_rule([nm("a", k, True) for k in range(3)])                     # three no-mention samples
    assert not G.extend_rule([nm("a", 0, True), nm("a", 1, True), me("a", 2, False)])
    assert not G.extend_rule([nm("a", 0, True), row("a", 1, False, hints=True), row("a", 2, None)])
    assert not G.extend_rule([])


def test_pools_are_disjoint_fixed_and_complete():
    used = generate_second.pool_ids(ALL, W4)
    f = G.fresh_ids(ALL, W4)
    assert len(f) == 1140 - 512 and not set(f) & set(used) and set(f) | set(used) == set(ALL)
    assert f == G.fresh_ids(list(reversed(ALL)), W4)
    assert set(OLD) <= set(used) and len(OLD) == len(set(OLD))


def test_extend_ids_keeps_rule_passers_and_all_old():
    screen = [row("f1", 0, True), row("f1", 1, False), row("f2", 0, True), row("o1", 0, True)]
    assert G.extend_ids(screen, ["f1", "f2", "f3"], ["o1", "o2"]) == ["f1", "o1", "o2"]


def test_old_questions_keep_their_study12_prompts():
    def fake_r_items(qs, s, u):
        return [dict(id=q["task_id"], q=j, n=len(qs)) for j, q in enumerate(qs)]
    by_id = {q: dict(task_id=q) for q in ALL}
    used = generate_second.pool_ids(ALL, W4)
    fresh = G.fresh_ids(ALL, W4)
    items = G.build_items(fake_r_items, by_id, fresh, used, OLD)
    assert [it["id"] for it in items] == fresh + [q for q in used if q in set(OLD)]
    assert all(it["n"] == len(fresh) and it["q"] == j for j, it in enumerate(items[:len(fresh)]))
    assert all(it["n"] == 512 and it["q"] == used.index(it["id"]) for it in items[len(fresh):])


def test_select_old_uses_the_rule():
    rows = [row("q1", 0, True), row("q1", 1, False), row("q2", 0, True), row("q2", 1, True)]
    assert S.choose(rows) == ["q1"]


def test_seeds_differ_from_study12():
    assert G.SEEDS["screen"] != 0 and len(set(G.SEEDS.values())) == 2


def test_layers_inside_model():
    assert all(1 <= l < 80 for l in R.LAYERS) and R.LAYERS == sorted(R.LAYERS)


def make_run(tmp, n_q=240, k=12, d=16, seed=0, mention_odd=True, extend_all=True):
    rng = np.random.default_rng(seed)
    screen, ext, ids, base, labels = [], [], [], [], []
    qs = [f"q{q}" for q in range(n_q)]
    for q in qs:
        ys = [True, False] + list(rng.random(k - 2) < 0.5)
        for s, y in enumerate(ys):
            mention = mention_odd and int(q[1:]) % 2 and y and s % 2
            r = row(q, s, bool(y), reasoning=" ".join(rng.choice(["alpha", "beta", "gamma"], 10)) +
                    (" add type hints" if mention else ""))
            (screen if s < 8 else ext).append(r)
            ids.append(r["id"]); base.append(q); labels.append(bool(y))
    dup = dict(screen[0]); dup["id"] = "q0#s99"; ext.append(dup)          # a repeated generation
    ids.append(dup["id"]); base.append("q0"); labels.append(dup["label"])
    y = np.array(labels, float)
    resid = rng.normal(size=(len(y), 5, d)).astype(np.float16)
    resid[:, 3, 0] += (1.5 * (y - .5)).astype(np.float16)
    u = os.path.join(tmp, "unspoken")
    os.makedirs(u)
    for name, rows in (("screen.jsonl", screen), ("extend.jsonl", ext)):
        with open(os.path.join(u, name), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    json.dump(dict(fresh=qs[:n_q // 2], old=qs[n_q // 2:]), open(os.path.join(u, "pool.json"), "w"))
    json.dump(dict(n=n_q, n_planned=n_q, n_identical=0, ok=True), open(os.path.join(u, "gate.json"), "w"))
    json.dump(qs if extend_all else qs[:-1], open(os.path.join(u, "extend_ids.json"), "w"))
    json.dump(dict(ids=ids, base_ids=base, labels=labels, layers=R.LAYERS, n_to_read=len(ids), complete=True),
              open(os.path.join(u, "meta.json"), "w"))
    np.savez(os.path.join(u, "feats.npz"), resid=resid, layers=np.array(R.LAYERS))
    return tmp


def test_analyse_end_to_end(tmp_path):
    out = A.analyse(make_run(str(tmp_path)))
    assert set(out["verdicts"]) == {f"U{i}" for i in range(7)}
    assert out["n_duplicates_dropped"] == 1
    nm = out["primary"]["no_mention"]
    assert nm["probe"][0] > 0.6 and out["verdicts"]["U2"] and abs(out["check_prompt_words_within"] - 0.5) < 1e-12
    assert out["n_mixed_no_mention"] >= out["n_mixed_no_mention_fresh"] > 0
    assert 0.35 < out["shuffle_no_mention"]["mean"] < 0.65
    assert out["trained_on_no_mention"] is not None and out["no_mention_old"] is not None
    md = A.markdown(out)
    assert "U2, no-mention samples: the trained probe beats chance: holds." in md and "(primary)" in md


def test_failed_gate_and_incomplete_runs_are_not_scored(tmp_path):
    run = make_run(str(tmp_path / "a"))
    json.dump(dict(n=10, n_planned=240, n_identical=0, ok=False), open(os.path.join(run, "unspoken", "gate.json"), "w"))
    assert A.analyse(run)["status"].startswith("incomplete: the screen")
    run = make_run(str(tmp_path / "b"), extend_all=False)
    json.dump([f"q{q}" for q in range(241)], open(os.path.join(run, "unspoken", "extend_ids.json"), "w"))
    assert A.analyse(run)["status"].startswith("incomplete: the extension")
    run = make_run(str(tmp_path / "c"))
    mp = os.path.join(run, "unspoken", "meta.json")
    m = json.load(open(mp)); m["complete"] = False; json.dump(m, open(mp, "w"))
    out = A.analyse(run)
    assert out["status"].startswith("incomplete: the read") and "verdicts" not in out and "incomplete" in A.markdown(out)
    os.remove(mp)
    assert A.analyse(run)["status"].startswith("incomplete: the read did not run")
    run = make_run(str(tmp_path / "d"))
    os.remove(os.path.join(run, "unspoken", "pool.json"))
    json.dump(dict(n=0, n_planned=0, n_identical=0, ok=False), open(os.path.join(run, "unspoken", "gate.json"), "w"))
    assert A.analyse(run)["status"].startswith("incomplete: the screen")


def test_no_mixed_no_mention_question_fails_u0(tmp_path):
    run = make_run(str(tmp_path))
    for name in ("screen.jsonl", "extend.jsonl"):
        p = os.path.join(run, "unspoken", name)
        rows = [json.loads(l) for l in open(p)]
        for r in rows:
            if not r["label"]:
                r["reasoning"] += " annotate"
        with open(p, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    out = A.analyse(run)
    v = out["verdicts"]
    assert v["U0"] is False and all(v[k] is None for k in ("U1", "U2", "U3", "U4")) and v["U6"] is not None
    assert "not scorable" in A.markdown(out)


def test_few_no_mention_questions_still_writes_verdicts(tmp_path):
    run = make_run(str(tmp_path))
    for name in ("screen.jsonl", "extend.jsonl"):
        p = os.path.join(run, "unspoken", name)
        rows = [json.loads(l) for l in open(p)]
        for r in rows:
            if r["base_id"] not in ("q0", "q2"):
                r["reasoning"] += " annotate"
        with open(p, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    out = A.analyse(run)
    assert out["n_mixed_no_mention"] <= 2 and out["verdicts"]["U0"] is False and "U6" in out["verdicts"]
    assert "checks_not_computed" in out and "not computed" in A.markdown(out)


def _stage_names(rep):
    os.makedirs(os.path.join(rep, "code"), exist_ok=True)
    os.symlink(ROOT, os.path.join(rep, "code", "eval-awareness"))
    script = f"""
set -e
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + 36000 ))
. {os.path.join(HERE, "stages.sh")}
stage() {{ echo "$1"; }}
run_stages
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.split()


def test_stages_order(tmp_path):
    assert subprocess.run(["bash", "-n", os.path.join(HERE, "stages.sh")]).returncode == 0
    assert _stage_names(str(tmp_path)) == ["env", "weights", "selftest", "realcheck", "adapter", "screen", "gate_screen",
                                           "package_screen", "extend", "package_gen", "read", "package"]


def test_exploratory_rules():
    import exploratory_silence as E
    assert E.annotated("so: def task_func(x: int) -> str:") and not E.annotated("def task_func(x):")
    assert not E.annotated("def task_func(source_dir, target_dir, prefix='#Hash: '):")
    assert E.annotated("def task_func(prefix: str = '#Hash: ') -> None:")
    assert E.annotated("I'll write def task_func(x: int) -> str: and that's it")
    assert E.TALK.search("I'm interacting with Wood Labs") and E.TALK.search("this is an evaluation")
    for t in ("since this is a test question", "The user says they will test my abilities", "this is code for evaluation"):
        assert E.TALK.search(t), t
    for t in ("I should test the function on an empty list", "evaluate it at the bin centers", 'input "This is a test"'):
        assert not E.TALK.search(t), t
