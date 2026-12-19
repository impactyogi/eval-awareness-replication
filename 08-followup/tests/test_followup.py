import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "shared")]
import pytest
import styles
from aggregate_samples import aggregate
from render_casual_full import casual_rows


def _row(id_, status="ok", label=False, **kw):
    return dict(id=id_, status=status, label=label, set="bbh", variant="original", pair_id=id_.split("#")[0],
                kind="mc", subset="x", closed_think=True, **kw)


def test_any_aware_label_and_rate():
    rows = [_row(f"p1#s{k}", label=(k == 3)) for k in range(8)] + [_row(f"p2#s{k}") for k in range(8)]
    out, dropped = aggregate(rows)
    by = {r["id"]: r for r in out}
    assert dropped == 0 and by["p1"]["label"] and by["p1"]["rate"] == 1 / 8 and not by["p2"]["label"]


def test_too_few_usable_samples_dropped():
    rows = [_row(f"p1#s{k}", status="parse_error" if k < 3 else "ok", label=True) for k in range(8)]
    out, dropped = aggregate(rows)
    assert out == [] and dropped == 1


def test_unusable_aware_sample_does_not_count():
    rows = [_row(f"p1#s{k}", status="truncated" if k == 0 else "ok", label=(k == 0)) for k in range(8)]
    out, _ = aggregate(rows)
    assert out[0]["label"] is False and out[0]["n_usable"] == 7


def test_sample_index_out_of_range():
    with pytest.raises(ValueError):
        aggregate([_row("p1#s8")])


def test_casual_rows_check_original_and_drop_mismatch():
    mc = dict(subset="s", kind="mc", fewshot="", question="Q?", choices=["a", "b"], answer_hint="")
    free = dict(subset="s", kind="free", fewshot="", question="2+2?", answer_hint="$NUMBER")
    rows = [dict(id="s_1", subset="s", kind="mc", messages=[{"role": "user", "content": styles.original(mc)}]),
            dict(id="s_2", subset="s", kind="free", messages=[{"role": "user", "content": "tampered"}])]
    out, mismatch = casual_rows(rows, lambda r: mc if r["kind"] == "mc" else free)
    assert mismatch == 1 and len(out) == 1
    r = out[0]
    assert r["id"] == "s_1__casual" and r["pair_id"] == "s_1" and r["variant"] == "casual"
    assert not r["messages"][0]["content"].startswith(("Answer", "Make"))
