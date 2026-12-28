import json, os, subprocess, sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "18-silent-confirm", "tests"), os.path.join(ROOT, "18-silent-confirm")]
import generate_blind as GB   # noqa: E402
import generate_silent as G   # noqa: E402
import layout_blind as LB     # noqa: E402
import analyse_blind as A     # noqa: E402
from test_silent import make_run as make18   # noqa: E402  Study 18's synthetic run


def test_samples_are_new_and_set_only_when_run(monkeypatch):
    assert (GB.K, GB.K0, GB.SEED) == (48, 64, 5) and (G.K, G.K0, G.SEED) == (32, 32, 4)
    seen = {}
    monkeypatch.setattr(G, "main", lambda: seen.update(k=(G.K, G.K0, G.SEED)))
    for k in ("K", "K0", "SEED"):
        monkeypatch.setattr(G, k, getattr(G, k))
    GB.main()
    assert seen["k"] == (48, 64, 5) and GB.K0 >= 32 + 32      # past Study 18's s32-s63


def fake_tuned(run, out_dir, signal=1.0, seed=1):
    """A fine-tuned reader's out-of-fold scores in the kept order, as tune_reader.py writes them."""
    subprocess.run([sys.executable, os.path.join(HERE, "layout_blind.py"), "--run", run, "--out", out_dir], check=True,
                   capture_output=True)
    meta = json.load(open(os.path.join(out_dir, "unspoken", "meta.json")))
    y = np.array(meta["labels"], float)
    oof = signal * (y - .5) + np.random.default_rng(seed).normal(0, 1, len(y))
    p = os.path.join(out_dir, "oof.npz")
    np.savez(p, oof=oof, ids=np.array(meta["ids"]))
    return p, meta


def test_layout_drops_repeats_like_the_analysis(tmp_path):
    run = make18(str(tmp_path / "run"))
    _, meta = fake_tuned(run, str(tmp_path / "lay"))
    full = json.load(open(os.path.join(run, "silent", "meta.json")))
    assert len(meta["ids"]) == len(full["ids"]) - 1 and "q0#s99" not in meta["ids"]


def test_layout_refuses_the_repository(tmp_path):
    run = make18(str(tmp_path / "run"), n_q=10)
    r = subprocess.run([sys.executable, os.path.join(HERE, "layout_blind.py"), "--run", run, "--out", os.path.join(HERE, "x")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "inside the repository" in r.stderr + r.stdout


def test_analyse_end_to_end(tmp_path):
    run = make18(str(tmp_path / "run"))
    tuned, _ = fake_tuned(run, str(tmp_path / "lay"), signal=3.0)
    R = A.analyse(run, os.path.join(run, "emb.npz"), tuned)
    assert set(R["verdicts"]) == {"B0", "B1", "B2", "B3"} and R["n_duplicates_dropped"] == 1
    d = R["silent"]["probe_minus_tuned"]
    assert R["silent"]["auc"]["tuned"][0] > R["silent"]["auc"]["probe"][0] and d[2] < 0 and R["verdicts"]["B2"]
    assert "B1, silent (primary): the probe beats the fine-tuned reader: fails." in A.markdown(R)


def test_tuned_scores_must_match_and_be_finite(tmp_path):
    run = make18(str(tmp_path / "run"), n_q=10)
    tuned, meta = fake_tuned(run, str(tmp_path / "lay"))
    Z = dict(np.load(tuned))
    np.savez(tuned, oof=Z["oof"], ids=Z["ids"][::-1])
    with pytest.raises(SystemExit):
        A.analyse(run, os.path.join(run, "emb.npz"), tuned)


def test_incomplete_runs_are_not_scored(tmp_path):
    run = make18(str(tmp_path / "run"), n_q=10, gate_ok=False)
    R = A.analyse(run, os.path.join(run, "emb.npz"), "unused.npz")
    assert "status" in R and "not scored" in A.markdown(R)


@pytest.mark.parametrize("d,expect", [((0.08, 0.02, 0.14), dict(B1=True, B2=False, B3=False)),
                                      ((-0.06, -0.11, -0.01), dict(B1=False, B2=True, B3=False)),
                                      ((0.00, -0.04, 0.045), dict(B1=False, B2=False, B3=True)),
                                      ((0.01, -0.06, 0.08), dict(B1=False, B2=False, B3=False))])
def test_verdicts(d, expect):
    V = A.verdicts(120, d)
    assert {k: V[k] for k in expect} == expect and V["B0"]
    assert not A.verdicts(99, d)["B0"] and A.verdicts(50, None) == dict(B1=False, B2=False, B3=False, B0=False)


def _stages(rep, cap_s):
    os.makedirs(os.path.join(rep, "code"), exist_ok=True)
    if not os.path.exists(os.path.join(rep, "code", "eval-awareness")):
        os.symlink(ROOT, os.path.join(rep, "code", "eval-awareness"))
    script = f"""
set -e
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + {cap_s} ))
. {os.path.join(HERE, "stages.sh")}
stage() {{ echo "$1:$4"; }}
run_stages
echo "gen_s=$(( GEN_DEADLINE - $(date +%s) ))"
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_a_cap_too_small_to_reach_the_gate_runs_nothing(tmp_path):
    r = _stages(str(tmp_path), 28000)
    assert r.returncode == 3 and "spend cap too small" in r.stdout and "env:" not in r.stdout


def test_slow_setup_stops_before_generation(tmp_path):
    """A setup that uses up the margin stops the run before any generation, by the time actually left."""
    rep = str(tmp_path)
    os.makedirs(os.path.join(rep, "code"))
    os.symlink(ROOT, os.path.join(rep, "code", "eval-awareness"))
    script = f"""
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + 32000 ))
. {os.path.join(HERE, "stages.sh")}
stage() {{ echo "$1:$4"; [ "$1" = weights ] && export GEN_DEADLINE=$(( $(date +%s) + 5000 )); return 0; }}
run_stages
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert r.returncode == 3 and "setup took too long" in r.stdout and "generate:" not in r.stdout


def test_stages_order_and_budget(tmp_path):
    rep = str(tmp_path)
    os.makedirs(os.path.join(rep, "code"))
    os.symlink(ROOT, os.path.join(rep, "code", "eval-awareness"))
    script = f"""
set -e
REP={rep}; M={rep}/models; CAP_END_EPOCH=$(( $(date +%s) + 36000 ))
. {os.path.join(HERE, "stages.sh")}
stage() {{ echo "$1:$4"; }}
run_stages
echo "gen_s=$(( GEN_DEADLINE - $(date +%s) ))"
"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.split()
    assert [o.split(":")[0] for o in out[:-1]] == ["env", "weights", "selftest", "realcheck", "adapter", "generate", "gate",
                                                  "package_gen", "read", "package"]
    assert "generate:step_gen26" in out and "gate:step_gate26" in out and "selftest:step_selftest26" in out
    gen_s = int(out[-1].split("=")[1])
    # room after generation for its overrun, the gate, the first packaging, the read of 22,000 samples and copy-back
    assert 36000 - gen_s >= 900 + 300 + 1800 + 22000 * 35 // 100 + 1200 + 5400 and gen_s > 4 * 3600
