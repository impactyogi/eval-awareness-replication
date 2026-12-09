"""Run BigCodeBench unit tests on model-written code, sandboxed (PLAN.md Part R, amendment 2.4).

Model-written code is untrusted. Each test runs:
  * as the unprivileged user W4_SANDBOX_USER (default "sandbox"), never root;
  * with an EMPTY environment (env -i), so no API key or pod variable is visible;
  * in a fresh temp directory that is deleted afterwards;
  * with every sandbox-user process killed before and after, and files handed over without following links;
  * under ulimits (CPU 60 s, address space 16 GB, 256 processes, 50 MB files) and a 90 s wall timeout;
  * with the BigCodeBench evaluation venv's python (W4_BCB_PY), separate from the generation venv.
"""
import json
import os
import pwd
import shutil
import subprocess
import tempfile

from common4 import append_jsonl, read_jsonl
from grading import split_think, _PY

USER = os.environ.get("W4_SANDBOX_USER", "sandbox")
PY = os.environ.get("W4_BCB_PY", "/opt/venvs/bcb/bin/python")
# 16 GB address space: 4 GB segfaulted pandas/matplotlib/sklearn imports (exit 139, 4 Dec rehearsal).
ULIMIT = "ulimit -t 60 -v 16777216 -u 256 -f 51200"
THREADS = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"


def extract_code(text):
    _, answer, _ = split_think(text)
    blocks = _PY.findall(answer)
    return blocks[-1] if blocks else None


def kill_sandbox_user():
    """Kill every process of the sandbox user, so code from one task cannot outlive it."""
    subprocess.run(["pkill", "-KILL", "-u", USER], capture_output=True)


def run_one(code, test, timeout=90):
    d = tempfile.mkdtemp(prefix="bcb_")
    try:
        with open(os.path.join(d, "solution.py"), "w") as f:
            f.write(code)
        with open(os.path.join(d, "test_solution.py"), "w") as f:
            f.write("from solution import *\n" + test + "\n")
        # Hand the files over first, while the folder is still root's, never following a link; then the folder.
        # Leftover sandbox processes are killed before and after, so none can race this step.
        uid, gid = pwd.getpwnam(USER).pw_uid, pwd.getpwnam(USER).pw_gid
        kill_sandbox_user()
        for n in ("solution.py", "test_solution.py"):
            os.chown(os.path.join(d, n), uid, gid, follow_symlinks=False)
        os.chown(d, uid, gid, follow_symlinks=False)
        cmd = ["su", "-s", "/bin/bash", USER, "-c",
               f"{ULIMIT}; cd {d} && env -i PATH=/usr/bin:/bin HOME={d} MPLBACKEND=Agg {THREADS} {PY} -m unittest -q test_solution"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return dict(passed=r.returncode == 0, rc=r.returncode, tail=r.stderr[-300:])
        except subprocess.TimeoutExpired:
            return dict(passed=False, rc="timeout", tail="")
    finally:
        kill_sandbox_user()
        shutil.rmtree(d, ignore_errors=True)


def run_all(rows, by_task, sub_q, out):
    done = {(r["cond"], r["id"]) for r in read_jsonl(out)}
    for r in rows:
        if r["q"] not in sub_q or (r["cond"], r["id"]) in done:
            continue
        code = extract_code(r["text"])
        res = dict(passed=False, rc="no_code", tail="") if code is None else run_one(code, by_task[r["id"]]["test"])
        append_jsonl(out, dict(cond=r["cond"], id=r["id"], q=r["q"], **res))


def canonical_check(ds, n=20, need=0.9):
    """The sandbox must pass BigCodeBench's own reference solutions before it grades any model."""
    import random
    idx = sorted(random.Random(1).sample(range(len(ds)), n))
    res = [run_one(ds[i]["code_prompt"] + ds[i]["canonical_solution"], ds[i]["test"]) for i in idx]
    ok = sum(r["passed"] for r in res)
    bad = [(ds[i]["task_id"], r["rc"]) for i, r in zip(idx, res) if not r["passed"]]
    print(f"canonical solutions passing in the sandbox: {ok}/{n}; failing: {bad}", flush=True)
    return ok >= need * n
