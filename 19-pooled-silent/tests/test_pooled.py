import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import analyse_pooled as A  # noqa: E402


def part(ids, base, sha):
    rows = {i: dict(id=i, base_id=b, gen_sha=g) for i, b, g in zip(ids, base, sha)}
    return dict(ids=ids), rows, None, None


def test_first_of_identical_works_within_and_across_studies():
    p14 = part(["a", "b", "c"], ["q1", "q1", "q2"], ["x", "x", "y"])
    p18 = part(["d", "e", "f"], ["q1", "q2", "q2"], ["x", "z", "z"])
    m14, m18 = A.first_of_identical([p14, p18])
    assert m14.tolist() == [True, False, True] and m18.tolist() == [False, True, False]


def make18(tmp_path, ids, emb_ids, ok=True, complete=True):
    d = tmp_path / "silent"
    d.mkdir()
    (d / "gate.json").write_text(json.dumps(dict(ok=ok)))
    (d / "silent.jsonl").write_text("".join(json.dumps(dict(id=i, base_id="q", gen_sha=i, reasoning="")) + "\n" for i in ids))
    (d / "meta.json").write_text(json.dumps(dict(ids=ids, labels=[1, 0], base_ids=["q", "q"], layers=[20], complete=complete,
                                                 n_to_read=len(ids))))
    np.savez(tmp_path / "emb.npz", emb=np.zeros((len(ids), 3)), ids=np.array(emb_ids))


def rejects(tmp_path):
    try:
        A.load18(str(tmp_path), str(tmp_path / "emb.npz"))
    except SystemExit:
        return True
    return False


def test_load18_accepts_a_complete_run(tmp_path):
    make18(tmp_path, ["a", "b"], ["a", "b"])
    assert not rejects(tmp_path)


def test_load18_rejects_embeddings_out_of_order(tmp_path):
    make18(tmp_path, ["a", "b"], ["b", "a"])
    assert rejects(tmp_path)


def test_load18_rejects_an_incomplete_read(tmp_path):
    make18(tmp_path, ["a", "b"], ["a", "b"], complete=False)
    assert rejects(tmp_path)


def test_load18_rejects_a_failed_gate(tmp_path):
    make18(tmp_path, ["a", "b"], ["a", "b"], ok=False)
    assert rejects(tmp_path)


def test_markdown_reports_an_empty_silent_subset_without_crashing():
    sub = dict(n_samples=10, n_mixed=3, auc={k: (0.6, 0.55, 0.65) for k in A.NAMES},
               diff={k: (0.01, -0.01, 0.03) for k in ("probe_minus_bow", "probe_minus_reader", "reader_minus_bow")})
    R = dict(n_from_14=5, n_from_18=5, n_duplicates_dropped=0, n_questions=3, layers_chosen=[20], silent=None,
             no_mention=sub, all=sub, verdicts=dict(P1=False, P2=False, P3=False, P4=False))
    md = A.markdown(R)
    assert "cannot hold" in md and "No shuffle draw" in md and "silent (primary)" not in md


def test_load14_rejects_an_incomplete_run(tmp_path):
    d = tmp_path / "unspoken"
    d.mkdir()
    (d / "gate.json").write_text(json.dumps(dict(ok=False)))
    try:
        A.load14(str(tmp_path), str(tmp_path / "emb.npz"))
    except SystemExit:
        return
    raise AssertionError("a failed Study 14 gate was accepted")
