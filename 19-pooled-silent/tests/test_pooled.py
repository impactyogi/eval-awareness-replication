import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import analyse_pooled as A  # noqa: E402


def test_load18_keeps_first_of_identical_generations(tmp_path):
    d = tmp_path / "silent"
    d.mkdir()
    rows = [dict(id="q1#s0", base_id="q1", gen_sha="a", reasoning="x"), dict(id="q1#s1", base_id="q1", gen_sha="a", reasoning="x"),
            dict(id="q1#s2", base_id="q1", gen_sha="b", reasoning="y"), dict(id="q2#s0", base_id="q2", gen_sha="a", reasoning="z")]
    (d / "silent.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = [r["id"] for r in rows]
    (d / "meta.json").write_text(json.dumps(dict(ids=ids, labels=[1, 0, 0, 1], base_ids=["q1", "q1", "q1", "q2"], layers=[20])))
    np.savez(tmp_path / "emb.npz", emb=np.zeros((4, 3)), ids=np.array(ids))
    _, _, _, keep, _ = A.load18(str(tmp_path), str(tmp_path / "emb.npz"))
    assert keep.tolist() == [True, False, True, True]


def test_load18_rejects_embeddings_out_of_order(tmp_path):
    d = tmp_path / "silent"
    d.mkdir()
    (d / "silent.jsonl").write_text(json.dumps(dict(id="a", base_id="q", gen_sha="1", reasoning="")) + "\n"
                                    + json.dumps(dict(id="b", base_id="q", gen_sha="2", reasoning="")) + "\n")
    (d / "meta.json").write_text(json.dumps(dict(ids=["a", "b"], labels=[1, 0], base_ids=["q", "q"], layers=[20])))
    np.savez(tmp_path / "emb.npz", emb=np.zeros((2, 3)), ids=np.array(["b", "a"]))
    try:
        A.load18(str(tmp_path), str(tmp_path / "emb.npz"))
    except SystemExit:
        return
    raise AssertionError("out-of-order embeddings were accepted")
