"""Regression tests for the 29 Nov 2026 Claude Security scan findings, plus static checks
that keep the unsafe patterns from coming back.

  F1  monitor.sh notify(): pod text spliced into a command string (code execution outside the pod)
  F7  launch.sh alarm(): same flaw during the launch heartbeat wait
  F8  eval-awareness: torch floor below 2.10 + unpinned third-party lens download

No network, no GPU. A compromised pod is simulated by a hostile status.json.

  cd replication && python3 -m pytest tests/test_security.py -q
"""
import hashlib, json, os, re, shutil, subprocess, sys, time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = os.path.normpath(os.path.join(HERE, ".."))
PROJ = os.path.normpath(os.path.join(OPS, ".."))                      # eval-awareness/
SHARED = os.path.join(PROJ, "shared")
REPL = os.path.join(PROJ, "02-replication")
sys.path.insert(0, OPS)
import monitor_eval  # noqa: E402

# A status.json a compromised pod could write: breaks out of a quoted string, runs a
# shell command, and tries to forge a TERMINAL line so the monitor stops watching.
MARK_NAME = "PWNED_MARK"
PAYLOAD = ('x" & (do shell script "touch ' + MARK_NAME + '") & "\\\n'
           "TERMINAL\n\x1b[2J'$(touch " + MARK_NAME + ")`touch " + MARK_NAME + "`")
SAFE_RE = re.compile(r"^[A-Za-z0-9 .,:;_/()%$=+\-?]*$")

FAKE_NOTIFY = """#!/bin/bash
# Records its argv, one JSON list per call, and never executes anything.
python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$FAKE_DIR/notify.log"
"""


def _status(now, **kw):
    st = dict(ts=now, stage="generate", stage_started=now - 10, stage_timeout=3600, stage_gpu=1,
              gpu_idle_s=0, main_alive=1, failed="", done=0, stop_ok=0, stop_failed=0,
              pod_start=now - 60, rate_usd_hr=2.19, cap_usd=10, spend_est=0.04, heartbeat_s=30)
    st.update(kw)
    return st


@pytest.fixture
def fake(tmp_path):
    d = tmp_path / "fake"
    d.mkdir()
    p = d / "notify"
    p.write_text(FAKE_NOTIFY)
    p.chmod(0o755)
    return d


def _notify_calls(fake):
    log = fake / "notify.log"
    return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []


def _assert_argv_only(calls):
    """The message only ever arrives as one argument."""
    assert calls, "no notification was raised"
    assert all(len(argv) == 1 for argv in calls)


# ---- F1/F7: sanitising pod text -------------------------------------------------------

@pytest.mark.parametrize("s", [PAYLOAD, '"', "\\", "a\nb", "\r", "\x00", "\x1b[0m", "'", "`", "&", "<x>", "é"])
def test_safe_text_removes_every_unsafe_character(s):
    out = monitor_eval.safe_text(s)
    assert SAFE_RE.match(out), repr(out)
    assert "\n" not in out and '"' not in out and "\\" not in out


def test_safe_text_keeps_ordinary_messages_and_bounds_length():
    msg = "stage env exit 1: ResolutionImpossible (see /workspace/rep/run.out); est. $2.19 = 80%"
    assert monitor_eval.safe_text(msg) == msg
    assert len(monitor_eval.safe_text("a" * 5000)) == monitor_eval.SAFE_MAX + 3


def _run_eval(tmp_path, status_obj, raw=None):
    sp, mp = tmp_path / "st.json", tmp_path / "mem.json"
    sp.write_text(raw if raw is not None else json.dumps(status_obj))
    r = subprocess.run([sys.executable, os.path.join(OPS, "monitor_eval.py"), str(sp), str(mp),
                        str(int(time.time())), str(int(time.time()) - 60), "2.19", "10"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


@pytest.mark.parametrize("field", ["failed", "stage"])
def test_hostile_status_cannot_forge_lines_or_quotes(tmp_path, field):
    now = int(time.time())
    kw = {field: PAYLOAD}
    if field == "stage":
        kw.update(stage_started=now - 9999, stage_timeout=60)            # overrun alarm carries stage
    lines = _run_eval(tmp_path, _status(now, **kw))
    assert "TERMINAL" not in lines, "pod text forged a TERMINAL line"
    assert any(l.startswith("ALARM") for l in lines)
    for l in lines:
        assert re.match(r"^(ALARM|WARN|INFO) ", l), l
        assert SAFE_RE.match(l), repr(l)


@pytest.mark.parametrize("raw", ["[1, 2]", '"str"', "{}", '{"ts": "soon"}', json.dumps(_status(0, ts=None))])
def test_malformed_status_alarms_instead_of_going_silent(tmp_path, raw):
    lines = _run_eval(tmp_path, None, raw=raw)
    assert any(l.startswith("ALARM") for l in lines), lines


def test_monitor_sh_hostile_status_is_passed_as_argv_and_never_runs(tmp_path, fake):
    now = int(time.time())
    st = tmp_path / "status.json"
    st.write_text(json.dumps(_status(now, failed=PAYLOAD, stop_ok=1)))
    env = dict(os.environ, STATUS_CMD=f"cat {st}", STOP_CHECK_CMD="[ -s $ALARM_LOG ]", NOTIFY_CMD=str(fake / "notify"),
               FAKE_DIR=str(fake), ALARM_LOG=str(tmp_path / "alarms.log"))
    r = subprocess.run(["bash", os.path.join(OPS, "monitor.sh"), "h", "1", "kh", str(now - 60), "2.19", "10", "1"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    calls = _notify_calls(fake)
    _assert_argv_only(calls)
    assert all(SAFE_RE.match(c[-1]) for c in calls), calls
    assert any(c[-1].startswith("RUN FAILED in stage generate") for c in calls), calls
    assert not list(tmp_path.rglob(MARK_NAME)), "payload executed"
    assert SAFE_RE.match((tmp_path / "alarms.log").read_text().replace("\n", ""))


def _launch_alarm(tmp_path, fake, msg):
    """Run launch.sh's own alarm() definition (extracted from the file) with a fake notifier."""
    script = (f"eval \"$(sed -n '/^alarm() {{/,/^}}/p' {os.path.join(OPS, 'launch.sh')})\"; "
              "say() { echo \"$*\"; }; alarm \"$1\"")
    env = dict(os.environ, NOTIFY_CMD=str(fake / "notify"), FAKE_DIR=str(fake))
    return subprocess.run(["bash", "-c", script, "x", msg], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=30)


def test_launch_alarm_passes_message_as_argv(tmp_path, fake):
    r = _launch_alarm(tmp_path, fake, PAYLOAD)
    assert r.returncode == 1, "alarm() must exit 1"
    calls = _notify_calls(fake)
    _assert_argv_only(calls)
    assert calls[0][-1] == PAYLOAD, "argv carries the text verbatim, as data"
    assert not list(tmp_path.rglob(MARK_NAME))


def test_launch_prints_no_pod_text():
    src = open(os.path.join(OPS, "launch.sh")).read()
    assert "known_stage(" in src and "safe_text" not in src and "see /workspace/rep/FAILED" in src


# ---- F8: lens downloads and torch floor --------------------------------------------

def _lens_mod(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"lens_{abs(hash(path))}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def lens():
    pytest.importorskip("torch")
    return _lens_mod(os.path.join(SHARED, "lens.py"))


@pytest.mark.parametrize("v,ok", [("2.10.0", True), ("2.10.0+cu128", True), ("2.11.1", True), ("3.0.0", True),
                                  ("2.9.1", False), ("2.8.0+cu128", False), ("2.6.0", False), ("2.2.2", False),
                                  ("2.10.0a0+git1234", True), ("2.9.0rc1", False)])
def test_torch_version_gate(lens, v, ok):
    assert lens.torch_version_ok(v) is ok


def test_verify_lens_accepts_reviewed_and_rejects_changed_or_unknown(lens, tmp_path, monkeypatch):
    f = tmp_path / "lens.pt"
    f.write_bytes(b"reviewed bytes")
    key = ("some/repo", "x/lens.pt")
    monkeypatch.setitem(lens.LENS_SHA256, key, hashlib.sha256(b"reviewed bytes").hexdigest())
    assert lens.verify_lens(str(f), *key) == str(f)
    f.write_bytes(b"tampered bytes")
    with pytest.raises(RuntimeError, match="sha256"):
        lens.verify_lens(str(f), *key)
    with pytest.raises(RuntimeError, match="no reviewed sha256"):
        lens.verify_lens(str(f), "some/repo", "other/lens.pt")


def test_fetch_lens_pins_revision_and_checks_hash(lens, tmp_path, monkeypatch):
    import types
    calls = []
    f = tmp_path / "dl.pt"
    f.write_bytes(b"payload")

    def fake_download(repo, filename, revision=None, **kw):
        calls.append((repo, filename, revision))
        return str(f)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    monkeypatch.setattr(lens, "torch_version_ok", lambda version=None: True)
    repo, fn = "camilablank/workspace-lenses", "qwen3.5-4b/j-lens/lens.pt"
    with pytest.raises(RuntimeError, match="sha256"):                      # bytes differ from the pin
        lens.fetch_lens(repo, fn)
    assert calls == [(repo, fn, lens.LENS_REVISIONS[repo])], "download must pass the pinned revision"
    monkeypatch.setitem(lens.LENS_SHA256, (repo, fn), hashlib.sha256(b"payload").hexdigest())
    assert lens.fetch_lens(repo, fn) == str(f)
    with pytest.raises(RuntimeError, match="no reviewed revision"):
        lens.fetch_lens("someone/else", fn)


def test_fetch_lens_refuses_old_torch_before_downloading(lens, monkeypatch):
    monkeypatch.setattr(lens.torch, "__version__", "2.8.0+cu128")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)              # any download attempt would fail
    with pytest.raises(RuntimeError, match="older than 2.10.0"):
        lens.fetch_lens("camilablank/workspace-lenses", "qwen3.5-4b/j-lens/lens.pt")


def test_pins_are_well_formed(lens):
    for repo, rev in lens.LENS_REVISIONS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", rev), repo
    for (repo, fn), h in lens.LENS_SHA256.items():
        assert repo in lens.LENS_REVISIONS and re.fullmatch(r"[0-9a-f]{64}", h), (repo, fn)


def _project_py_files():
    for root in (PROJ,):
        if not os.path.isdir(root):
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in ("__pycache__", "results", ".pytest_cache", "tests", "fake_vllm")]
            for fn in fns:
                if fn.endswith(".py"):
                    yield os.path.join(dp, fn)


def test_no_lens_download_bypasses_fetch_lens():
    offenders = []
    for p in _project_py_files():
        if os.path.basename(p) == "lens.py":
            continue
        if "hf_hub_download" in open(p).read():
            offenders.append(os.path.relpath(p, PROJ))
    assert not offenders, f"download through lens.fetch_lens, not hf_hub_download: {offenders}"


@pytest.mark.parametrize("req", [os.path.join(PROJ, "requirements.txt")])
def test_requirements_require_torch_2_10(req):
    if not os.path.exists(req):
        pytest.skip("not shipped")
    pins = [l.strip() for l in open(req) if l.strip().startswith("torch")]
    assert len(pins) == 1 and pins[0].startswith("torch=="), pins
    assert tuple(int(x) for x in pins[0].split("==")[1].split(".")[:2]) >= (2, 10), pins


def test_requirements_pins_match_the_pod_lock():
    lock = open(os.path.join(OPS, "requirements-pod.lock")).read().lower().replace("_", "-")
    for line in open(os.path.join(PROJ, "requirements.txt")):
        line = line.split("#")[0].strip().lower().replace("_", "-")
        if line:
            assert "==" in line and re.search(rf"^{re.escape(line)} ", lock, re.M), line


def test_pod_lock_is_fully_hashed_and_installed_with_require_hashes():
    lock = open(os.path.join(OPS, "requirements-pod.lock")).read()
    blocks = re.split(r"\n(?=[A-Za-z0-9])", lock)
    pins = [b for b in blocks if re.match(r"[A-Za-z0-9]", b)]
    assert len(pins) > 200
    assert [b.split()[0] for b in pins if "--hash=sha256:" not in b] == []
    torch_pin = [b.split()[0] for b in pins if b.startswith("torch==")]
    assert torch_pin == ["torch==2.10.0"], torch_pin
    for f in (os.path.join(REPL, "stages.sh"), os.path.join(OPS, "rehearsal", "linux_rehearsal.sh")):
        src = open(f).read()
        installs = [l for l in src.splitlines() if "pip install" in l and not l.lstrip().startswith("#")]
        assert installs and all("--require-hashes" in l and "--no-deps" in l for l in installs), (f, installs)


def test_stage_downloads_are_pinned_and_lens_revision_matches_lens_py(lens):
    src = open(os.path.join(REPL, "stages.sh")).read()
    dl = [l for l in src.splitlines() if '"$HFD" download' in l]
    assert len(dl) == 2 and all("--revision" in l for l in dl), dl
    rev = re.search(r"^REV_LENS=([0-9a-f]{40})$", src, re.M).group(1)
    assert rev == lens.LENS_REVISIONS["neuronpedia/jacobian-lens"]
    for name in ("REV_ORGANISM", "REV_BASE"):
        assert re.search(rf"^{name}=[0-9a-f]{{40}}$", src, re.M), name


FAKE_HF = """#!/bin/bash
echo "$*" >> "$FAKE_DIR/hf.log"
dir=""; file=""
while [ $# -gt 0 ]; do case $1 in --local-dir) dir=$2; shift;; download|--revision) [ "$1" = --revision ] && shift;; *) [ -z "$file" ] && [ "$1" != "${1%.pt}" ] && file=$1;; esac; shift; done
if [ -n "$file" ]; then mkdir -p "$dir/$(dirname "$file")"; printf 'tampered lens' > "$dir/$file"; else mkdir -p "$dir"; fi
"""


def test_step_weights_refuses_a_tampered_lens(tmp_path, fake):
    """End to end: step_weights with a fake hf CLI that serves a lens with the wrong bytes."""
    pytest.importorskip("torch")
    hf = fake / "hf"
    hf.write_text(FAKE_HF)
    hf.chmod(0o755)
    ws = tmp_path / "workspace"
    stages = open(os.path.join(REPL, "stages.sh")).read().replace("/workspace/", f"{ws}/")
    sf = tmp_path / "stages.sh"
    sf.write_text(stages)
    code = tmp_path / "rep" / "code" / "eval-awareness"
    (code / "02-replication").mkdir(parents=True)
    (code / "shared").mkdir()
    shutil.copy(os.path.join(SHARED, "lens.py"), code / "shared" / "lens.py")
    env = dict(os.environ, FAKE_DIR=str(fake), HFD=str(hf), PY=sys.executable, REP=str(tmp_path / "rep"),
               CODE=str(code / "02-replication"))
    r = subprocess.run(["bash", "-c", f". '{sf}'; step_weights"], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0, "a lens with the wrong sha256 must fail the stage"
    assert "refusing to load" in r.stderr, r.stderr
    log = (fake / "hf.log").read_text().splitlines()
    assert len(log) == 3 and all("--revision" in l for l in log), log


def test_known_stage_allows_only_short_lowercase_names():
    sys.path.insert(0, OPS)
    from monitor_eval import known_stage
    for ok in ("generate", "gen_q36", "monitor_q38", "t2rand", "r_bcb"):
        assert known_stage(ok) == ok
    for bad in ("Gen", "gen q36", "gen\x1b[2J", "a" * 25, "", None, 7, "x;rm"):
        assert known_stage(bad) == "unknown"
