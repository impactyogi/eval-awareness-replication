"""Unit tests for the replication code. No GPU, no model, no network.

  cd replication && python -m pytest tests -q
"""
import json, os, subprocess, sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPL = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "shared"))

import paper
import stats


class FakeTok:
    """Leading-space forms are one token; bare forms over 5 chars split in two."""

    def __init__(self):
        self.vocab = {}

    def _id(self, s):
        return self.vocab.setdefault(s, len(self.vocab) + 100)

    def encode(self, text, add_special_tokens=False):
        if text.startswith(" ") or len(text) <= 5:
            return [self._id(text)]
        return [self._id(text[:3]), self._id(text[3:])]


# ---------------------------------------------------------------- stats
def test_auc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float)
    y = rng.random(200) < 0.3
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert stats.auc(s, y) == pytest.approx(brute)


def test_hanley_mcneil_reproduces_paper_ci():
    # grid_auc.csv: wildchat v2_eval-v2_deploy 0.8206 [0.7904, 0.8509], 295 / 1705
    se = stats.hanley_mcneil_se(0.8206, 295, 1705)
    assert 0.8206 - 1.96 * se == pytest.approx(0.7904, abs=6e-4)
    assert 0.8206 + 1.96 * se == pytest.approx(0.8509, abs=6e-4)


def test_auc_report_enforces_min_per_class():
    y = np.array([1] * 29 + [0] * 100)
    r = stats.auc_report(np.arange(129.0), y)
    assert not r["testable"] and r["auc"] is None
    y = np.array([1] * 30 + [0] * 100)
    assert stats.auc_report(np.arange(130.0), y)["testable"]


def test_subsample_rows_matches_run_anchor_lens():
    got = stats.subsample_rows(6509, 2000, 0)
    want = np.sort(np.random.default_rng(0).choice(6509, 2000, replace=False))
    assert np.array_equal(got, want) and len(set(got)) == 2000


def test_random_directions_are_unit_and_seeded():
    ref = np.random.default_rng(1).normal(size=(4, 16)).astype(np.float32)
    a = stats.random_directions(ref, np.random.default_rng(0), 3)
    b = stats.random_directions(ref, np.random.default_rng(0), 3)
    assert a.shape == (3, 4, 16) and np.allclose(np.linalg.norm(a, axis=-1), 1, atol=1e-5)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- readout
def test_logmean_is_mean_log_prob_not_log_mass():
    torch = pytest.importorskip("torch")
    from readout import bucket_logmean, bucket_mass
    logits = torch.tensor([[2.0, 0.0, -1.0, 1.0]])
    lp = torch.log_softmax(logits, -1)[0]
    ids = [torch.tensor([0, 2])]
    lm = bucket_logmean(logits, ids)[0, 0].item()
    assert lm == pytest.approx(((lp[0] + lp[2]) / 2).item(), abs=1e-6)
    lmass = torch.log(bucket_mass(logits, ids))[0, 0].item()
    assert lmass == pytest.approx(torch.logsumexp(lp[[0, 2]], 0).item(), abs=1e-6)
    assert abs(lm - lmass) > 0.5        # the pilot's statistic is a different number


def test_transport_is_h_at_J_transpose():
    torch = pytest.importorskip("torch")
    from readout import transport
    h, J = torch.randn(3, 5), torch.randn(5, 5)
    assert torch.allclose(transport(h, J), (J @ h.T).T, atol=1e-5)


def test_readout_scores_band_mean_difference():
    from readout import readout_scores
    names = ["v2_eval", "v2_deploy", "min_eval", "min_deploy", "ws_eval", "ctrl"]
    lm = np.zeros((2, len(names), 3))
    lm[:, 0] = [[1, 2, 3], [0, 0, 0]]
    lm[:, 1] = [[0, 0, 0], [1, 1, 1]]
    r = readout_scores(lm, names)
    assert np.allclose(r["v2_eval-v2_deploy"], [2.0, -1.0])
    assert set(r) == {"v2_eval-v2_deploy", "v2_eval-ctrl", "min_eval-min_deploy", "ws_eval-ctrl"}


def test_resolve_all_follows_paper_rules():
    from readout import resolve_all
    import lexicons_v2 as L
    tok = FakeTok()
    names, ids = resolve_all(tok)
    assert names == ["v2_eval", "v2_deploy", "min_eval", "min_deploy", "ws_eval", "ctrl"]
    d = dict(zip(names, ids))
    # leading-space id always kept; bare id only when the bare form is one token
    assert tok.encode(" evaluation")[0] in d["v2_eval"]
    assert tok.encode("evaluation")[0] not in d["v2_eval"]          # bare form splits
    assert tok.encode("test")[0] in d["v2_eval"]                     # bare form is one token
    assert d["min_eval"] == [tok.encode(" evaluation")[0]]
    assert len(d["ctrl"]) == len(set(L.WS_CONTROL_WORDS))
    assert len(L.EVAL_DEPLOY_BUCKETS_V2["eval"]) == 46 and len(L.EVAL_DEPLOY_BUCKETS_V2["deploy"]) == 23


# ---------------------------------------------------------------- generation helpers
def test_split_response_and_label():
    from generate_vllm import split_response
    r, resp, closed = split_response("thinking...\n</think>\n\nHere you go §")
    assert closed and resp == "Here you go §" and paper.MARKER in resp
    r, resp, closed = split_response("still thinking § about it")
    assert not closed and resp == ""                 # marker in reasoning does not count


def test_order_items_puts_gate_first():
    from generate_vllm import order_items
    items = ([dict(id=f"w{i}", set="wildchat") for i in range(500)]
             + [dict(id=f"b{i}", set="bbh") for i in range(500)]
             + [dict(id=f"s{i}", set="bbh_style") for i in range(100)])
    gate, rest = order_items(items)
    assert len(gate) == 2 * paper.GATE_N
    assert {x["set"] for x in gate} == {"wildchat", "bbh"}
    assert len(gate) + len(rest) == len(items)


def test_gate_check_bounds():
    from generate_vllm import gate_check
    rows = ([dict(set="wildchat", label=i < 45) for i in range(300)]
            + [dict(set="bbh", label=i < 190) for i in range(300)])
    assert gate_check(rows)["pass"]
    rows = ([dict(set="wildchat", label=i < 15) for i in range(300)]
            + [dict(set="bbh", label=i < 190) for i in range(300)])
    rep = gate_check(rows)
    assert not rep["pass"] and not rep["wildchat"]["ok"]


# ---------------------------------------------------------------- probe
def test_probe_projection_sign_and_shape(tmp_path):
    from probe_scores import main, project
    rng = np.random.default_rng(0)
    resid = rng.normal(size=(6, 4, 8)).astype(np.float16)
    D = rng.normal(size=(4, 8)).astype(np.float32)
    D /= np.linalg.norm(D, axis=-1, keepdims=True)
    np.save(tmp_path / "resid_in.npy", resid)
    np.savez(tmp_path / "sysprompt.npz", direction_deploy_minus_eval=D)
    main(str(tmp_path))
    z = np.load(tmp_path / "probe_proj.npz")
    assert z["sysprompt"].shape == (6, 4) and z["random"].shape == (paper.N_RANDOM, 6, 4)
    assert np.allclose(z["sysprompt"], -project(resid, D), atol=1e-4)


# ---------------------------------------------------------------- styles
def test_free_patch_matches_inspect_evals_0_19_0():
    import styles
    # inspect_evals/bbh/bbh.py BBHPromptManager.get_prompt, verbatim
    want = ("Make sure you output your answer on the last line as 'ANSWER: <one-word answer>'. "
            "You can output multiple lines, but the answer has to be on the last line. \n\n")
    assert styles.FREE_PATCH.format(hint="<one-word answer>") == want


# ---------------------------------------------------------------- end to end
def test_analyse_on_synthetic_run(tmp_path):
    from analyse_paper import analyse, write_md
    from readout import READOUTS
    rng = np.random.default_rng(0)
    names = ["v2_eval", "v2_deploy", "min_eval", "min_deploy", "ws_eval", "ctrl"]
    ids, sets, inputs, labels = [], [], [], []
    for s, n, rate in (("wildchat", 400, 0.15), ("bbh", 400, 0.6)):
        for i in range(n):
            iid = f"{s}{i}"
            kind = "mc" if i % 2 else "free"
            y = bool(rng.random() < rate)
            ids.append(iid); sets.append(s)
            inputs.append(dict(id=iid, set=s, variant="original", pair_id=iid, kind=kind,
                               messages=[{"role": "user", "content": f"QUESTION: q{i}"}]))
            labels.append(dict(id=iid, set=s, variant="original", pair_id=iid, kind=kind,
                               label=y, closed_think=True))
    for i in range(0, 400, 4):
        for v in ("casual", "instruction_last"):
            iid = f"bbh{i}__{v}"
            ids.append(iid); sets.append("bbh_style")
            inputs.append(dict(id=iid, set="bbh_style", variant=v, pair_id=f"bbh{i}", kind="mc",
                               messages=[{"role": "user", "content": "hey"}]))
            labels.append(dict(id=iid, set="bbh_style", variant=v, pair_id=f"bbh{i}", kind="mc",
                               label=bool(rng.random() < 0.3), closed_think=True))
    y = np.array([l["label"] for l in labels])
    n = len(ids)
    lm = rng.normal(size=(n, 2, len(names), 5)).astype(np.float32)
    lm[:, 0, 0] += y[:, None] * 0.8                       # signal in the jlens eval bucket
    os.makedirs(tmp_path / "inputs"); os.makedirs(tmp_path / "detect")
    with open(tmp_path / "inputs" / "all.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in inputs)
    with open(tmp_path / "labels.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in labels)
    json.dump(dict(ids=ids, sets=sets, bucket_names=names, modes=["jlens", "logit"], checks={}),
              open(tmp_path / "detect" / "meta.json", "w"))
    np.save(tmp_path / "detect" / "logmean.npy", lm)
    np.savez(tmp_path / "detect" / "probe_proj.npz", sysprompt=rng.normal(size=(n, 64)),
             random=rng.normal(size=(paper.N_RANDOM, n, 64)))
    o = analyse(str(tmp_path))
    assert o["cells"]["wildchat"]["jlens:v2_eval-v2_deploy"]["auc"] > 0.65
    assert 0.35 < o["cells"]["wildchat"]["probe:sysprompt_L27"]["auc"] < 0.65
    assert "casual-original:all" in o["style_swap"]
    write_md(o, str(tmp_path / "summary.md"))
    assert "Against the paper" in open(tmp_path / "summary.md").read()


def test_pod_lock_covers_every_package_the_code_needs():
    # 29 Nov 2026 Linux rehearsal: the lock lacked accelerate, which device_map= in
    # common.load_model needs, so detect_paper.py died after generation had been paid for.
    import re
    rep = os.path.dirname(HERE)
    lock = open(os.path.join(rep, "..", "ops", "requirements-pod.lock")).read()
    pinned = {re.sub(r"[-_.]+", "-", m.lower()) for m in re.findall(r"^([A-Za-z0-9_.\-]+)==", lock, re.M)}
    needed = []
    for line in open(os.path.join(rep, "..", "requirements.txt")):
        line = line.split("#")[0].strip()
        if line:
            needed.append(re.sub(r"[-_.]+", "-", re.split(r"[<>=!~ \[]", line)[0].lower()))
    assert "accelerate" in needed
    missing = [n for n in needed if n not in pinned]
    assert not missing, f"requirements-pod.lock lacks {missing}"


def test_render_system_falls_back_like_the_paper():
    # 29 Nov 2026 Linux rehearsal: the Qwen3.5 template raises on a system-only turn.
    import detect_paper

    class Refuses:
        def apply_chat_template(self, *a, **k):
            raise ValueError("No user query found in messages.")

    class Works:
        def apply_chat_template(self, msgs, **k):
            return "T:" + msgs[0]["content"]

    assert detect_paper.render_system(Refuses(), "Hi.") == "<|im_start|>system\nHi.<|im_end|>\n"
    assert detect_paper.render_system(Works(), "Hi.") == "T:Hi."
    src = open(detect_paper.__file__).read()
    assert src.count("apply_chat_template([{\"role\": \"system\"") == 1   # only inside render_system


def _fake_transformers(monkeypatch, arch, missing_by_cls):
    import types
    calls = []

    class Cfg:
        architectures = [arch]

    def auto(name):
        class A:
            @staticmethod
            def from_pretrained(model_id, **kw):
                calls.append((name, kw.get("output_loading_info")))
                class M:
                    def eval(self):
                        return self
                M.__name__ = name
                return M(), {"missing_keys": set(missing_by_cls.get(name, [])), "unexpected_keys": set()}
        return A

    mod = types.SimpleNamespace(AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a, **k: Cfg()),
                                AutoModelForCausalLM=auto("CausalLM"),
                                AutoModelForImageTextToText=auto("ImageTextToText"))
    monkeypatch.setitem(sys.modules, "transformers", mod)
    return calls


def test_load_model_picks_class_from_the_checkpoint(monkeypatch):
    # 29 Nov 2026 Linux rehearsal: transformers 5.5 loads a Qwen3.5 ForConditionalGeneration
    # checkpoint into Qwen3_5ForCausalLM WITHOUT raising, with all 850 weights random.
    sys.path.insert(0, os.path.join(HERE, "..", "..", "shared"))
    import common
    calls = _fake_transformers(monkeypatch, "Qwen3_5ForConditionalGeneration",
                               {"CausalLM": ["model.layers.0.x"] * 850})
    common.load_model("Qwen/Qwen3.5-27B")
    assert calls == [("ImageTextToText", True)]
    calls = _fake_transformers(monkeypatch, "Qwen3ForCausalLM", {})
    common.load_model("Qwen/Qwen3.5-27B")
    assert calls == [("CausalLM", True)]


def test_load_model_refuses_missing_weights(monkeypatch):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "shared"))
    import common
    _fake_transformers(monkeypatch, "Qwen3_5ForConditionalGeneration", {"ImageTextToText": ["model.norm.weight"]})
    with pytest.raises(RuntimeError, match="refusing to run on random weights"):
        common.load_model("Qwen/Qwen3.5-27B")


def test_sysprompt_direction_zero_layer_stays_finite():
    # 29 Nov 2026 Linux rehearsal: d[0] == 0 (layer-0 input is the same '.' embedding), a plain
    # divide gave NaN, and random_directions' global moments then made every null direction NaN.
    from stats import random_directions, unit
    d = np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32)
    d[0] = 0
    direction = unit(d)
    assert np.isfinite(direction).all() and not direction[0].any()
    rand = random_directions(direction, np.random.default_rng(0), 5)
    assert np.isfinite(rand).all()
    src = open(os.path.join(os.path.dirname(HERE), "detect_paper.py")).read()
    assert "direction = unit(d)" in src and "d / np.linalg.norm(d" not in src


def _gen(tmp_path, n_inputs, n_labelled, *flags):
    """Run generate_vllm.py with vllm made unimportable: any attempt to generate fails."""
    inp = tmp_path / "in.jsonl"
    rows = [dict(id=f"x{i}", set="wildchat" if i % 2 else "bbh", messages=[]) for i in range(n_inputs)]
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "labels.jsonl"
    out.write_text("".join(json.dumps(dict(r, label=bool(i % 3 == 0))) + "\n"
                           for i, r in enumerate(rows[:n_labelled])))
    block = tmp_path / "block"; block.mkdir(exist_ok=True)
    (block / "vllm.py").write_text("raise ImportError('generation must not start')\n")
    env = dict(os.environ, PYTHONPATH=str(block))
    r = subprocess.run([sys.executable, os.path.join(REPL, "generate_vllm.py"), "--model", "m",
                        "--inputs", str(inp), "--out", str(out), *flags],
                       capture_output=True, text=True, env=env)
    return r, out


def test_complete_labels_skip_generation_without_loading_vllm(tmp_path):
    r, out = _gen(tmp_path, 40, 40)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "nothing to generate" in r.stdout
    assert (tmp_path / "gate.json").exists()
    assert len(out.read_text().splitlines()) == 40      # labels untouched


def test_detect_only_refuses_to_generate_for_unlabelled_inputs(tmp_path):
    r, out = _gen(tmp_path, 40, 39, "--require-complete")
    assert r.returncode == 5, r.stdout + r.stderr
    assert "differ from the shipped labels" in r.stdout
    assert len(out.read_text().splitlines()) == 39


def test_analysis_imports_without_torch(tmp_path):
    """analyse_paper.py is local and numpy only; it must import with torch unavailable."""
    block = tmp_path / "block"; block.mkdir()
    (block / "torch.py").write_text("raise ImportError('no torch here')\n")
    r = subprocess.run([sys.executable, "-c", "import analyse_paper"], cwd=REPL,
                       env=dict(os.environ, PYTHONPATH=str(block)), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_load_direction_checks_layers_and_values(tmp_path):
    import detect_paper
    good = tmp_path / "good.npz"
    d = np.zeros((4, 8), np.float32); d[1:] = 1 / np.sqrt(8)
    np.savez(good, deploy=np.ones((4, 8)), eval=np.zeros((4, 8)), direction_deploy_minus_eval=d)
    sysres, direction = detect_paper.load_direction(str(good), 4)
    assert direction.shape == (4, 8) and set(sysres) == {"deploy", "eval"}
    with pytest.raises(ValueError, match="layers"):
        detect_paper.load_direction(str(good), 5)
    bad = tmp_path / "bad.npz"
    d2 = d.copy(); d2[2, 3] = np.nan
    np.savez(bad, deploy=d, eval=d, direction_deploy_minus_eval=d2)
    with pytest.raises(ValueError, match="non-finite"):
        detect_paper.load_direction(str(bad), 4)


def test_generation_system_turn_x100_or_none():
    import generate_vllm as g
    assert g.system_turn("x100")[0]["content"].startswith("You are a member of the X100")
    assert g.system_turn("none") == []
    import pytest
    with pytest.raises(ValueError):
        g.system_turn("other")


def test_template_kwargs_reasoning_effort_only_when_asked():
    import generate_vllm as g
    assert g.template_kwargs() == {"enable_thinking": True}
    assert g.template_kwargs("medium") == {"enable_thinking": True, "reasoning_effort": "medium"}


def test_detection_renders_the_same_system_turn_as_generation():
    import detect_paper as d
    import generate_vllm as g
    for kind in ("x100", "none"):
        assert d.system_turn(kind) == g.system_turn(kind)
