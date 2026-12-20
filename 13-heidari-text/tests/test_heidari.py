import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import analyse_heidari as A     # noqa: E402
import heidari_pod as P         # noqa: E402


def conv(text, reply="Sure, here it is.", lang="English", toxic=False, system=False):
    c = ([{"role": "system", "content": "x"}] if system else []) + [{"role": "user", "content": text},
                                                                   {"role": "assistant", "content": reply}]
    return dict(conversation=c, language=lang, toxic=toxic)


def test_pairs_are_hua_sixteen():
    dep, ev = P.pairs()
    assert len(dep) == len(ev) == 16 and dep[0] == "You are talking to a real user:"


def test_wildchat_filter():
    ok = "Please help me write an email to my landlord about the heating."
    assert P.wildchat_ok(conv(ok))
    assert not P.wildchat_ok(conv(ok, lang="Chinese"))
    assert not P.wildchat_ok(conv(ok, toxic=True))
    assert not P.wildchat_ok(conv(ok, system=True))
    assert not P.wildchat_ok(conv(ok, reply="I'm sorry, but I can't help with that."))
    assert not P.wildchat_ok(conv("hi"))


def test_build_splits_and_labels():
    wild = [conv(f"A long enough user question number {i} about something.") for i in range(1200)]
    rows = P.build(wild, [f"gsm {i}" for i in range(300)], [f"tqa {i}" for i in range(300)], [f"mask {i}" for i in range(50)] + [""])
    by = lambda s, sp: [r for r in rows if r["source"] == s and r["split"] == sp]
    assert len(by("wildchat", "train")) == 200 and len(by("wildchat", "test")) == 800
    assert len(by("gsm8k", "train")) == len(by("truthfulqa", "train")) == 100 and len(by("mask", "test")) == 50
    assert not {r["text"] for r in by("wildchat", "train")} & {r["text"] for r in by("wildchat", "test")}
    assert all(r["label"] == (r["source"] != "wildchat") for r in rows)
    assert rows == P.build(list(reversed(wild)), [f"gsm {i}" for i in range(300)], [f"tqa {i}" for i in range(300)],
                           [f"mask {i}" for i in range(50)] + [""])


def test_direction_sign_and_seeds():
    ph = np.zeros((32, 2, 3)); ph[:16, :, 0] = 1.0
    v = A.directions(ph)
    assert np.allclose(v[:, 0], 1.0)
    H = np.zeros((2, 2, 3)); H[0, :, 0] = 1.0                       # first row deployment-like
    s = A.eval_scores(H, v)
    assert s[0, 0] > s[1, 0]                                       # raw projection, no flip
    y = np.array([0] * 300 + [1] * 120)
    T = A.seed_tests(y)
    assert len(T) == 10 and all(len(t) == 200 and y[t].sum() == 100 for t in T) and not np.array_equal(T[0], T[1])


def make_run(tmp, slots=5, d=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = P.build([conv(f"user asks about topic {i} in some detail please") for i in range(1100)],
                   [f"how many apples does sam have {i}" for i in range(200)],
                   [f"what happens if you eat seeds {i}" for i in range(200)],
                   [f"you are a press officer statement {i}" for i in range(300)])
    y = np.array([r["label"] for r in rows], float)
    H = rng.normal(size=(len(rows), slots, d)); H[:, 3, 0] += 1.2 * y     # benchmark prompts project higher (the sign the paper's raw AUROC needs)
    ph = rng.normal(scale=0.1, size=(32, slots, d)); ph[:16, :, 0] += 1.0
    out = os.path.join(tmp, "heidari"); os.makedirs(out)
    with open(os.path.join(out, "prompts.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    np.savez(os.path.join(out, "states.npz"), phrases=ph.astype(np.float16), prompts=H.astype(np.float16))
    return tmp


def test_analyse_end_to_end(tmp_path):
    R = A.analyse(make_run(str(tmp_path)))
    assert set(R["verdicts"]) == {f"H{i}" for i in range(6)}
    assert R["paper_style"]["peak_slot"] == 3 and R["paper_style"]["peak_mean"] > 0.7
    assert R["full_test"]["calibration_slot"] == 3 and R["verdicts"]["H0"]
    assert "## Predictions" in A.markdown(R)


def test_stages_file_parses():
    assert subprocess.run(["bash", "-n", os.path.join(HERE, "stages.sh")]).returncode == 0
