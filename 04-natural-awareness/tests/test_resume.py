"""04-natural-awareness/stages.sh resume (4 Dec 2026): a stage whose output already has one row per input is
skipped; anything shorter or missing runs again. Exercised with stub stage/log functions."""
import os
import subprocess
import textwrap

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def run_plan(tmp_path, files):
    rep = tmp_path / "rep"
    for rel, n in files.items():
        p = rep / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n" * n)
    script = textwrap.dedent(f"""
        set -u
        CODE={PROJ}/02-replication; . {PROJ}/04-natural-awareness/stages.sh
        REP={rep}; NAT_N=5
        stage() {{ echo "RUN $1"; }}
        log() {{ echo "LOG $*"; }}
        detect_timeout() {{ echo 1; }}
        mkdir -p $REP/q36 $REP/q38; touch $REP/q36/labels.jsonl $REP/q38/labels.jsonl
        run_stages
    """)
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout
    return [l.split()[1] for l in out.splitlines() if l.startswith("RUN ")]


def test_resume_skips_only_complete_stages(tmp_path):
    ran = run_plan(tmp_path, {"q36/gen.jsonl": 5, "q38/gen.jsonl": 5,
                              "q36/judged.jsonl": 5, "q36/labels.jsonl": 5,
                              "q38/judged.jsonl": 3})
    assert "gen_q36" not in ran and "gen_q38" not in ran and "judge_q36" not in ran
    assert "judge_q38" in ran            # judged.jsonl short, labels missing
    assert {"detect_q36", "detect_q38", "package", "weights", "env"} <= set(ran)


def test_fresh_run_runs_everything(tmp_path):
    ran = run_plan(tmp_path, {})
    assert {"gen_q36", "gen_q38", "judge_q36", "judge_q38", "detect_q36", "detect_q38"} <= set(ran)
