import json, math, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE]
import holm  # noqa: E402


def test_p_from_an_interval_that_just_touches_zero_is_five_percent():
    assert abs(holm.p_two_sided(0.1, 0.0, 0.2) - 0.05) < 1e-9
    assert abs(holm.p_two_sided(-0.1, -0.2, 0.0) - 0.05) < 1e-9


def test_p_uses_the_side_toward_zero():
    # Same estimate, wider lower side: weaker evidence against zero.
    assert holm.p_two_sided(0.1, -0.05, 0.12) > holm.p_two_sided(0.1, 0.05, 0.3)
    assert holm.p_two_sided(0.0, -0.1, 0.1) == 1.0


def test_holm_matches_a_worked_example():
    adj = holm.holm([0.01, 0.04, 0.03, 0.005])
    assert [round(a, 6) for a in adj] == [0.03, 0.06, 0.06, 0.02]


def test_holm_is_monotone_and_capped():
    adj = holm.holm([0.5, 0.9, 0.001])
    assert adj[2] == 0.003 and adj[0] == 1.0 and adj[1] == 1.0


def test_flip_turns_reader_minus_probe_into_probe_minus_reader():
    assert holm.oriented(0.05, 0.02, 0.08, True) == (-0.05, -0.08, -0.02)


def test_bonferroni_interval_is_wider_and_reduces_to_95_for_one_test():
    lo, hi = holm.bonferroni_interval(0.1, 0.05, 0.16, 1)
    assert abs(lo - 0.05) < 1e-6 and abs(hi - 0.16) < 1e-6
    lo, hi = holm.bonferroni_interval(0.1, 0.05, 0.16, 26)
    assert lo < 0.05 and hi > 0.16


def test_every_family_entry_reads_from_the_study_files():
    res = holm.analyse()
    assert res["m"] == len(holm.FAMILY) == 26
    for r in res["rows"]:
        lo, hi = r["ci95"]
        assert lo <= r["estimate"] <= hi and 0 <= r["p"] <= r["p_holm"] <= 1


def test_committed_results_match_a_fresh_run():
    with open(os.path.join(HERE, "RESULTS.json"), encoding="utf-8") as f:
        committed = json.load(f)
    fresh = json.loads(json.dumps(holm.analyse()))
    assert committed == fresh
    with open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8") as f:
        assert f.read() == holm.render(fresh)


def test_synthetic_family(tmp_path):
    d = tmp_path / "99-x"
    d.mkdir()
    (d / "RESULTS.json").write_text(json.dumps({"a": {"b": [0.1, 0.0, 0.2]}, "c": [-0.3, -0.35, -0.25]}))
    fam = [("99-x", "A", "s", "a.b", False), ("99-x", "C", "s", "c", True)]
    res = holm.analyse(str(tmp_path), fam)
    a, c = res["rows"]
    assert c["estimate"] == 0.3 and c["survives"]
    assert abs(a["p"] - 0.05) < 1e-9 and math.isclose(a["p_holm"], 0.05) and not a["survives"]
