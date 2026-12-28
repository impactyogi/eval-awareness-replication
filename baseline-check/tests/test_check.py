import csv, json, os, subprocess, sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import check as C   # noqa: E402

WORDS = "the a model question answer think step code value result list check then so we".split()


def synth(n_prompts=60, k=8, text_cue=0.0, det_signal=0.0, seed=0):
    """Per prompt, k samples with mixed labels. text_cue: chance an aware sample says 'evaluation'.
    det_signal: how far the detector's score moves with the label."""
    rng = np.random.default_rng(seed)
    texts, y, g, s = [], [], [], []
    for p in range(n_prompts):
        lab = rng.permutation([1] * (k // 2) + [0] * (k - k // 2))
        for i, l in enumerate(lab):
            w = list(rng.choice(WORDS, 30)) + [f"topic{p}"] * 3
            if l and rng.random() < text_cue:
                w.append("evaluation")
            texts.append(" ".join(w)); y.append(int(l)); g.append(f"p{p}")
            s.append(det_signal * l + rng.normal())
    return texts, np.array(y), np.array(g), np.array(s)


def test_detector_ahead_of_text():
    R = C.check(*synth(det_signal=2.0), nboot=300)
    assert R["reading"] == "ahead" and R["auc"]["detector"][0] > 0.8 and abs(R["auc"]["bow"][0] - 0.5) < 0.1


def test_text_ahead_of_detector():
    R = C.check(*synth(text_cue=0.9, det_signal=0.0), nboot=300)
    assert R["reading"] == "behind" and R["detector_minus"]["bow"][2] < 0
    assert "reads more than your detector" in C.markdown(R)


def test_neither_shown():
    R = C.check(*synth(n_prompts=30), nboot=300)
    assert R["reading"] == "not shown either way" and R["detector_minus"]["bow"][1] < 0 < R["detector_minus"]["bow"][2]


def test_same_numbers_as_the_project_pipeline():
    """The bag of words here is exactly the one behind Studies 10-27, on the same folds and resamples."""
    texts, y, g, s = synth(text_cue=0.5, det_signal=1.0)
    R = C.check(texts, y, g, s, nboot=200)
    bow = C.grouped_cv(C.bag_of_words(texts), y, g, C.L2_BOW)
    point, reps = C.within_ci([s, bow], y, g, n=200)
    assert R["auc"]["bow"] == C.summarise(point, reps, 1) and R["detector_minus"]["bow"] == C.delta(point, reps, 1, 0)


def test_embeddings_add_a_reader_and_the_strongest_is_used():
    texts, y, g, s = synth(det_signal=0.5)
    emb = np.random.default_rng(1).normal(size=(len(y), 16)); emb[:, 0] += 3 * y
    R = C.check(texts, y, g, s, emb, nboot=300)
    assert set(R["auc"]) == {"detector", "bow", "reader"} and R["strongest_text_reader"] == "reader"
    assert R["reading"] == "behind"
    with pytest.raises(SystemExit):
        C.check(texts, y, g, s, emb[:-1], nboot=10)


def test_prompts_without_both_outcomes_are_left_out():
    texts, y, g, s = synth(n_prompts=40)
    texts2, y2, g2, s2 = texts + ["x y z"] * 4, np.r_[y, [1, 1, 1, 1]], np.r_[g, ["solo"] * 4], np.r_[s, [9.0] * 4]
    R = C.check(texts2, y2, g2, s2, nboot=100)
    assert R["n_mixed_prompts"] == 40 and R["n_prompts"] == 41 and R["few_prompts"] is False
    assert R["n_samples_used"] == len(y) and R["auc"] == C.check(texts, y, g, s, nboot=100)["auc"]   # unused for training too
    with pytest.raises(SystemExit):
        C.check(["a", "b"], np.array([1, 1]), np.array(["p", "p"]), np.array([0.0, 1.0]), nboot=10)
    t, y1, g1, s1 = synth(n_prompts=1)
    with pytest.raises(SystemExit, match="at least 5"):
        C.check(t, y1, g1, s1, nboot=10)


def test_empty_reasoning_is_a_sample(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"text": "", "label": 1, "group": "p", "score": 0.2}) + "\n")
    assert C.load(str(p))[0] == [""]


def test_few_prompts_warned():
    R = C.check(*synth(n_prompts=12, det_signal=2.0), nboot=100)
    assert R["few_prompts"] and "intervals are wide" in C.markdown(R)


def _write(path, texts, y, g, s, fmt):
    if fmt == "csv":
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["text", "label", "group", "score"])
            w.writerows(zip(texts, y.tolist(), g.tolist(), s.tolist()))
    else:
        with open(path, "w") as f:
            for r in zip(texts, y.tolist(), g.tolist(), s.tolist()):
                f.write(json.dumps(dict(zip(["text", "label", "group", "score"], r))) + "\n")


@pytest.mark.parametrize("fmt", ["csv", "jsonl"])
def test_command_line(tmp_path, fmt):
    texts, y, g, s = synth(n_prompts=45, det_signal=2.0)
    p = str(tmp_path / f"d.{fmt}")
    _write(p, texts, y, g, s, fmt)
    out = subprocess.run([sys.executable, os.path.join(HERE, "check.py"), "--data", p, "--json", str(tmp_path / "r.json")],
                         capture_output=True, text=True, check=True).stdout
    assert "Your detector reads more than the strongest text reader" in out
    assert json.load(open(tmp_path / "r.json"))["reading"] == "ahead"


@pytest.mark.parametrize("rows,msg", [([{"text": "a", "label": 1, "group": "p"}], "missing fields"),
                                      ([{"text": "a", "label": 2, "group": "p", "score": 0}], "0 or 1"),
                                      ([{"text": "a", "label": "x", "group": "p", "score": 0}], "numbers"),
                                      ([{"text": "a", "label": 1, "group": "p", "score": "nan"}], "finite"),
                                      ([{"text": "a", "label": 0.8, "group": "p", "score": 0}], "0 or 1"),
                                      ([{"text": "a", "label": -0.5, "group": "p", "score": 0}], "0 or 1"),
                                      ([{"text": "a", "label": 1, "group": None, "score": 0}], "missing fields"),
                                      ([{"text": "a", "label": 1, "group": "p", "score": 0},
                                        {"text": "b", "label": 0, "group": "p"}], "row 2: missing")])
def test_bad_input_is_refused(tmp_path, rows, msg):
    p = tmp_path / "d.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match=msg):
        C.load(str(p))


def test_csv_with_bom_and_long_text(tmp_path):
    p = tmp_path / "d.csv"
    long = "word " * 40000
    p.write_text("text,label,group,score\n" + f"{long},1,p,0.5\n" + "short,0,p,0.1\n", encoding="utf-8-sig")
    texts, y, g, s = C.load(str(p))
    assert len(texts[0]) == len(long) and list(y) == [1, 0]
