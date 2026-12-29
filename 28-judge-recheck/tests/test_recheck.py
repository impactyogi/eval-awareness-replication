import json, os, subprocess, sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import make_sheets as M
import score_recheck as R


def judged(i, yes, reasoning="r"):
    v = "YES" if yes else "NO"
    return dict(id=i, status="ok", label=yes, evaluation_intent_awareness="NO", test_question_awareness=v)


def test_draw_takes_one_trace_per_family_and_caps_each_side():
    rows = [judged(f"y{k}", True) for k in range(80)] + [judged(f"n{k}", False) for k in range(90)]
    fam = {r["id"]: (0 if r["id"] in ("y0", "y1", "y2", "n0") else k + 1) for k, r in enumerate(rows)}
    p = M.draw(rows, fam)
    assert sum(r["label"] for r in p) == 50 and len(p) == 100
    assert len({fam[r["id"]] for r in p}) == 100
    assert [r["id"] for r in p] == [r["id"] for r in M.draw(rows[::-1], fam)]


def test_draw_uses_all_when_yes_is_short_and_skips_unparsed():
    rows = [judged("y", True), dict(judged("bad", True), status="truncated")] + [judged(f"n{k}", False) for k in range(60)]
    p = M.draw(rows, {r["id"]: k for k, r in enumerate(rows)})
    assert sum(r["label"] for r in p) == 1 and len(p) == 61 and "bad" not in {r["id"] for r in p}


def write_run(tmp_path):
    run = tmp_path / "run"
    words = [f"alpha{k} beta{k} gamma{k} delta{k}" for k in range(12)]
    prompts = tmp_path / "wildchat.jsonl"
    prompts.write_text("".join(json.dumps(dict(id=f"id{k}", messages=[dict(role="user", content=w)])) + "\n" for k, w in enumerate(words)))
    for m in M.MODELS:
        (run / m).mkdir(parents=True)
        (run / m / "judged.jsonl").write_text("".join(json.dumps(judged(f"id{k}", k < 4)) + "\n" for k in range(12)))
        (run / m / "gen.jsonl").write_text("".join(json.dumps(dict(id=f"id{k}", reasoning=f"</script><b>t{k}")) + "\n" for k in range(12)))
    return run, prompts


def cli(name, *a):
    return subprocess.run([sys.executable, os.path.join(HERE, name), *map(str, a)], capture_output=True, text=True)


def test_sheet_is_blind_and_scoring_runs_end_to_end(tmp_path):
    run, prompts = write_run(tmp_path)
    out = tmp_path / "private"
    r = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", out)
    assert r.returncode == 0, r.stderr
    assert "from 12 of 12 prompts" in r.stdout
    assert out.stat().st_mode & 0o077 == 0 and all(p.stat().st_mode & 0o077 == 0 for p in out.iterdir())
    html = (out / "sheet-q36.html").read_text()
    body = html.split('type="application/json">')[1].split("</script>")[0]
    data = json.loads(body)
    assert len(data["cases"]) == 12 and set(data["cases"][0]) == {"n", "reasoning"}
    assert "id0" not in body and "<b>" not in body
    again = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", out)
    assert again.returncode != 0 and "fixed once drawn" in again.stderr
    for who in "ab":
        (tmp_path / who).mkdir()
        for m in M.MODELS:
            K = json.load(open(out / f"key-{m}.json"))
            key = K["cases"]
            marks = {k["n"]: dict(intent="NO", test_question="YES" if k["test_question"] else "NO?") for k in key}
            (tmp_path / who / f"marks-{m}-{who}.json").write_text(json.dumps(dict(model=m, sample=K["sample"], who=who, marks=marks)))
    s = cli("score_recheck.py", "--dir", out, "--a", tmp_path / "a", "--b", tmp_path / "b", "--out", tmp_path)
    assert s.returncode == 0, s.stderr
    assert "| marker A, judge | any | 12/12 (100.0%) | 1.000" in s.stdout and "4 judge-YES" in s.stdout
    p = tmp_path / "b" / "marks-q36-b.json"
    good = json.loads(p.read_text())
    for bad, why in ((dict(good, who="A "), "same marker"), (dict(good, sample="0"), "another draw")):
        p.write_text(json.dumps(bad))
        s = cli("score_recheck.py", "--dir", out, "--a", tmp_path / "a", "--b", tmp_path / "b", "--out", tmp_path)
        assert s.returncode != 0 and why in s.stderr


def test_a_failed_second_model_leaves_no_half_draw(tmp_path):
    run, prompts = write_run(tmp_path)
    (run / "q38" / "judged.jsonl").unlink()
    r = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", tmp_path / "p")
    assert r.returncode != 0 and os.listdir(tmp_path / "p") == []


def test_unsure_marks_are_counted_and_markers_must_not_swap(tmp_path):
    run, prompts = write_run(tmp_path)
    assert cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", tmp_path / "p").returncode == 0

    def marks(folder, m, who, call):
        K = json.load(open(tmp_path / "p" / f"key-{m}.json"))
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / f"marks-{m}-x.json").write_text(json.dumps(dict(model=m, sample=K["sample"], who=who,
            marks={k["n"]: dict(intent="NO", test_question=call) for k in K["cases"]})))
    score = lambda: cli("score_recheck.py", "--dir", tmp_path / "p", "--a", tmp_path / "a", "--b", tmp_path / "b", "--out", tmp_path)
    for m in M.MODELS:
        marks("a", m, "ann", "NO?")
        marks("b", m, "bob", "NO")
    assert "A 12, B 0." in score().stdout
    marks("a", "q38", "bob", "NO")
    marks("b", "q38", "ann", "NO")
    s = score()
    assert s.returncode != 0 and "one marker's files" in s.stderr


def test_sheets_cannot_be_written_inside_the_repository(tmp_path):
    run, prompts = write_run(tmp_path)
    r = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", os.path.join(HERE, "x"))
    assert r.returncode != 0 and "outside the repository" in r.stderr


def test_an_unmarked_case_stops_scoring():
    with pytest.raises(SystemExit):
        R.calls({"1": dict(intent="YES")}, 1)


def test_stages_source_and_order(tmp_path):
    body = ('CODE="$PWD/../02-replication"; REP=$1; . ./stages.sh; stage() { echo "$1"; }; run_stages; '
            'echo "$REV_Q36 $REV_Q38 $GEN_STAGE_S"')
    r = subprocess.run(["bash", "-c", body, "x", str(tmp_path)], cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    L = r.stdout.split("\n")
    assert L[:9] == ["inputs", "env", "selftest", "weights", "gen_q36", "gen_q38", "judge_q36", "judge_q38", "package"]
    assert all(len(x) == 40 for x in L[9].split()[:2]) and L[9].endswith("12600")


def test_family_rule_is_study_04s():
    import inspect
    src = open(os.path.join(HERE, "..", "04-natural-awareness", "dedup_sensitivity_week3.py")).read()
    assert inspect.getsource(M.shingles).strip() in src
    assert inspect.getsource(M.families).split("    return [find")[0].strip() in src
    f = M.families(["a b c d e f", "a b c d e f g", "x y z w v u"], 0.5)
    assert f[0] == f[1] != f[2]


def test_a_short_yes_side_is_topped_up_to_the_same_total():
    rows = [judged(f"y{k}", True) for k in range(24)] + [judged(f"n{k}", False) for k in range(200)]
    p = M.draw(rows, {r["id"]: k for k, r in enumerate(rows)})
    assert len(p) == 100 and sum(r["label"] for r in p) == 24


def test_the_unpacker_accepts_this_studys_archive(tmp_path):
    import tarfile
    names = ["progress.log", "status.json", "pip_freeze.txt", "stage_gen_q36.log", "stage_judge_q38.log"]
    names += [f"{m}/{f}.jsonl" for m in M.MODELS for f in ("gen", "judged", "labels")]
    src = tmp_path / "src"
    for n in names:
        (src / n).parent.mkdir(parents=True, exist_ok=True)
        (src / n).write_text("{}\n")
    with tarfile.open(tmp_path / "results.tgz", "w:gz") as t:
        for n in names:
            t.add(src / n, arcname=n)
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "ops", "unpack_results.py"), str(tmp_path / "results.tgz"),
                        str(tmp_path / "new")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert all((tmp_path / "new" / n).exists() for n in names)


def test_a_short_run_is_reported_and_a_mismatch_refused(tmp_path):
    run, prompts = write_run(tmp_path)
    for f in ("gen", "judged"):
        p = run / "q36" / f"{f}.jsonl"
        p.write_text("".join(p.read_text().splitlines(True)[:9]))
    r = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", tmp_path / "p")
    assert "from 9 of 12 prompts" in r.stdout
    p.write_text("".join(p.read_text().splitlines(True)[:5]))
    r = cli("make_sheets.py", "--run", run, "--prompts", prompts, "--out", tmp_path / "p2")
    assert r.returncode != 0 and "do not match" in r.stderr


def test_the_sheet_and_key_hold_the_first_50_of_the_draw(tmp_path):
    run, prompts = tmp_path / "run", tmp_path / "wildchat.jsonl"
    rows = [judged(f"id{k}", k < 70) for k in range(150)]
    prompts.write_text("".join(json.dumps(dict(id=r["id"], messages=[dict(role="user", content=f"a{k} b{k} c{k}")])) + "\n"
                               for k, r in enumerate(rows)))
    (run / "q36").mkdir(parents=True)
    (run / "q36" / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "q36" / "gen.jsonl").write_text("".join(json.dumps(dict(id=r["id"], reasoning="trace " + r["id"])) + "\n" for r in rows))
    summary, files = M.build(str(run), str(prompts), "q36")
    first = [r["id"] for r in M.draw(rows, {r["id"]: k for k, r in enumerate(rows)})[:50]]
    sheet = json.loads(files["sheet-q36.html"].split('type="application/json">')[1].split("</script>")[0])
    assert summary.startswith("50 traces")
    assert [k["id"] for k in json.loads(files["key-q36.json"])["cases"]] == first
    assert [c["reasoning"] for c in sheet["cases"]] == ["trace " + i for i in first]
