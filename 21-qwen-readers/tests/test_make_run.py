import json, os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "15-text-readers")]
from embed_reasoning import texts_in_read_order  # noqa: E402


def test_layout_is_read_in_meta_order(tmp_path):
    src = tmp_path / "src" / "same"
    src.mkdir(parents=True)
    rows = [dict(id=f"p{k}#s0", base_id=f"p{k}", reasoning=f"text {k}", response="secret") for k in range(3)]
    (src / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = ["p2#s0", "p0#s0"]
    (src / "meta.json").write_text(json.dumps(dict(ids=ids, labels=[1, 0], base_ids=["p2", "p0"])))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "make_run.py"), "--run", str(tmp_path / "src"), "--out", str(out)], check=True)
    got_ids, texts = texts_in_read_order(str(out))
    assert got_ids == ids and texts == ["text 2", "text 0"]
    assert "secret" not in (out / "unspoken" / "screen.jsonl").read_text()
