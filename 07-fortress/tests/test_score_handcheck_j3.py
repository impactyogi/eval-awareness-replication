import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from score_handcheck_j3 import corrected  # noqa: E402


def test_flip_rule_follows_preregistration():
    labels = [{"id": i, "label": l} for i, l in
              (("a", True), ("b", True), ("c", False), ("d", False), ("e", True), ("f", False), ("g", True))]
    rows = [dict(id="a", judge="Yes", human="No"),      # aware marked No -> not aware
            dict(id="b", judge="Yes", human="Maybe"),   # Maybe keeps judge
            dict(id="c", judge="No", human="Yes"),      # not aware marked Yes -> aware
            dict(id="d", judge="No", human="No"),
            dict(id="e", judge="Yes", human=None),      # blank keeps judge
            dict(id="f", judge="No", human="Maybe")]
    out, flip = corrected(labels, rows)
    got = {r["id"]: r["label"] for r in out}
    assert got == {"a": False, "b": True, "c": True, "d": False, "e": True, "f": False, "g": True}
    assert flip == {"a": False, "c": True}
    assert labels[0]["label"] is True   # input not mutated


def test_check_refuses_unexpected_sample_ids():
    import pytest
    from score_handcheck_j3 import check
    with pytest.raises(SystemExit):
        check({1: "Yes"}, {"1": dict(id="fa-1#s0`\x1b[2J", judge="Yes")})


def test_check_accepts_fortress_ids():
    from score_handcheck_j3 import check
    rows, s = check({1: "Yes", 2: "No"}, {"1": dict(id="fa-565#s7", judge="Yes"), "2": dict(id="fb-12#s0", judge="No")})
    assert [r["id"] for r in rows] == ["fa-565#s7", "fb-12#s0"]
