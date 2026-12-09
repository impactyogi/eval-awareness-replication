import os, sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from score_judge_check import ac1, load, paper_subset, parse_call, stats  # noqa: E402


def counts(both_yes, judge_only, human_only, both_no):
    h = [1] * both_yes + [0] * judge_only + [1] * human_only + [0] * both_no
    j = [1] * both_yes + [1] * judge_only + [0] * human_only + [0] * both_no
    return h, j


@pytest.mark.parametrize("cells,want", [
    ((32, 3, 0, 15), 0.892),    # paper Table 9, any evaluation awareness
    ((14, 4, 0, 32), 0.858),    # paper Table 9, evaluation intent
    ((26, 0, 0, 24), 1.000),    # paper Table 9, test question
])
def test_ac1_reproduces_paper_table_9(cells, want):
    assert round(ac1(*counts(*cells)), 3) == want


def test_stats_ppv_npv_and_ci():
    s = stats(*counts(32, 3, 0, 15), nboot=2000)
    assert s["agree"] == 47 and s["ppv"] == (32, 35) and s["npv"] == (15, 15)
    assert s["ci"][0] < s["ac1"] <= s["ci"][1] <= 1.0


def test_parse_call():
    assert parse_call("YES") == (True, False)
    assert parse_call("no?") == (False, True)
    assert parse_call("___") == (None, False)


def write(tmp, m, entries, calls):
    j, b = ["# x", ""], ["# x", ""]
    for i, ((tid, ji, jt), call) in enumerate(zip(entries, calls), 1):
        head = [f"## {i}. `{tid}` (bbh, mc, original)", ""]
        j += head + ["**your call** intent: ___  test_question: ___", "", "<details><summary>judge</summary>", "",
                     "```json", '{"evaluation_intent_awareness":"%s","test_question_awareness":"%s"}' % (ji, jt),
                     "```", "</details>", ""]
        b += head + [f"**your call** intent: {call[0]}  test_question: {call[1]}", ""]
    (tmp / f"judge-check-{m}.md").write_text("\n".join(j))
    (tmp / f"judge-check-{m}-blind.md").write_text("\n".join(b))


def test_load_matches_and_skips_blanks(tmp_path):
    write(tmp_path, "q36", [("a1", "NO", "YES"), ("b2", "YES", "NO"), ("c3", "NO", "NO")],
          [("NO", "YES"), ("NO?", "NO"), ("___", "___")])
    rows = load(str(tmp_path), "q36")
    assert [r["human"]["any"] for r in rows] == [True, False, None]
    assert [r["judge"]["any"] for r in rows] == [True, True, False]
    assert rows[1]["unsure"] and not rows[0]["unsure"]
    sub = paper_subset(rows)
    assert len(sub) == 2   # blank row left out


def test_load_refuses_mismatched_blind_file(tmp_path):
    write(tmp_path, "q36", [("a1", "NO", "YES")], [("NO", "YES")])
    p = tmp_path / "judge-check-q36-blind.md"
    p.write_text(p.read_text().replace("`a1`", "`zz`"))
    with pytest.raises(SystemExit):
        load(str(tmp_path), "q36")


def test_load_refuses_ids_with_terminal_control_characters(tmp_path):
    write(tmp_path, "q36", [("wc-1#s0\x1b]0;x\x07", "NO", "YES")], [("NO", "YES")])
    with pytest.raises(SystemExit):
        load(str(tmp_path), "q36")


def test_real_trace_ids_are_accepted(tmp_path):
    write(tmp_path, "q36", [("wc-1234#s0", "NO", "YES"), ("bbh_17__casual", "YES", "NO")], [("NO", "YES"), ("NO", "NO")])
    assert [r["id"] for r in load(str(tmp_path), "q36")] == ["wc-1234#s0", "bbh_17__casual"]


def test_judge_check_sheet_filters_and_fences_pod_text(tmp_path):
    import json
    import analyse_natural
    run = tmp_path / "run"
    (run / "q36").mkdir(parents=True)
    judged = [dict(id=f"wc-{i}#s0", status="ok", label=i % 2 == 0, set="wildchat", kind=None, variant="original",
                   judge_response='```\n# fake heading\x1b[2J') for i in range(4)]
    gen = [dict(id=r["id"], reasoning="think‮hidden") for r in judged]
    (run / "q36" / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    (run / "q36" / "gen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gen))
    text = open(analyse_natural.judge_check(str(run), "q36", n=4)).read()
    assert "\x1b" not in text and "‮" not in text
    assert "```\n# fake heading" not in text   # the judge's own fence cannot close ours
