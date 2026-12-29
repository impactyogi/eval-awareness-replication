"""Safety-layer tests: drive ops/podrun.sh with fake runpodctl / nvidia-smi / stages.

No GPU, no network, no pod. Each test reproduces a failure mode, most of them from the
28 Nov 2026 incident, and asserts the pod is stopped (fake runpodctl records the call)
and the reason is recorded.

  python3 -m pytest ops/tests/test_ops.py -q
"""
import json, os, signal, subprocess, sys, time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = os.path.normpath(os.path.join(HERE, ".."))
REPL = os.path.join(OPS, "..", "02-replication")
sys.path.insert(0, OPS)
import manifest  # noqa: E402
import monitor_eval  # noqa: E402

PODRUN = os.path.join(OPS, "podrun.sh")

FAKE_RUNPODCTL = """#!/bin/bash
echo "$*" >> "$FAKE_DIR/runpodctl.log"
case "$1" in
  get)  exit "${FAKE_GET_RC:-0}";;
  stop) sleep "${FAKE_STOP_SLEEP:-0}"; exit "${FAKE_STOP_RC:-0}";;
  *)    exit 0;;
esac
"""
FAKE_NVSMI = """#!/bin/bash
cat "$FAKE_DIR/gpu_util" 2>/dev/null || echo 55
"""


class Pod:
    """A fake pod: REP dir, fake binaries and a stages file; runs podrun.sh."""

    def __init__(self, tmp, stages, **env):
        self.dir = tmp
        self.rep = tmp / "rep"
        for name, body in [("runpodctl", FAKE_RUNPODCTL), ("nvidia-smi", FAKE_NVSMI)]:
            p = tmp / name
            p.write_text(body)
            p.chmod(0o755)
        self.stages = tmp / "stages.sh"
        self.stages.write_text(stages)
        # Never read the host's /etc/rp_environment: on a real pod it exports the real
        # RUNPOD_POD_ID, which would override "testpod" below.
        rp_env = tmp / "rp_environment"
        if not rp_env.exists():
            rp_env.write_text("")
        # No real RunPod key may reach the fake runpodctl, which logs its arguments.
        host = {k: v for k, v in os.environ.items() if not k.startswith("RUNPOD_")}
        self.env = dict(host, REP=str(self.rep), FAKE_DIR=str(tmp), RP_ENV_FILE=str(rp_env),
                        RUNPODCTL=str(tmp / "runpodctl"), NVSMI=str(tmp / "nvidia-smi"),
                        RUNPOD_POD_ID="testpod", POD_START_EPOCH=str(int(time.time())),
                        RATE_USD_HR="2.19", CAP_USD="100", HEARTBEAT_S="1",
                        STOP_GRACE_S="0", GPU_IDLE_S="600")
        self.env.update({k: str(v) for k, v in env.items()})
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(["bash", PODRUN, str(self.stages)], env=self.env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return self

    def calls(self):
        p = self.dir / "runpodctl.log"
        return p.read_text().splitlines() if p.exists() else []

    def stopped(self):
        return any(c.startswith("stop pod testpod") for c in self.calls())

    def failed(self):
        p = self.rep / "FAILED"
        return p.read_text().strip() if p.exists() else ""

    def status(self):
        return json.loads((self.rep / "status.json").read_text())

    def wait(self, cond, timeout=20):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if cond():
                    return True
            except (OSError, ValueError, KeyError):
                pass  # status.json not written yet, or mid-rename
            time.sleep(0.2)
        return False

    def cleanup(self):
        # Kill the stage tree first (timeout's process group), then main and guard,
        # so no test leaves orphans that slow later tests down.
        sp = self.rep / ".podrun" / "stage_pid"
        if sp.exists():
            try:
                pid = int(sp.read_text())
                if os.getpgid(pid) == pid:      # timeout leads its own group
                    os.killpg(pid, signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, ValueError, PermissionError):
                pass
        for f in ("guard.pid", "run.pid"):
            p = self.rep / f
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


@pytest.fixture
def make_pod(tmp_path):
    pods = []

    def _make(stages, **env):
        p = Pod(tmp_path, stages, **env)
        pods.append(p)
        return p.start()

    yield _make
    for p in pods:
        p.cleanup()


OK_STAGES = """
step_a() { echo a; }
step_b() { echo b > "$REP/b.txt"; }
run_stages() { stage a 30 0 step_a; stage b 30 0 step_b; }
"""


# G1: success path

def test_success_marks_done_and_stops_pod(make_pod):
    pod = make_pod(OK_STAGES)
    assert pod.wait(pod.stopped), pod.calls()
    assert (pod.rep / "DONE").exists() and not pod.failed()
    assert (pod.rep / "b.txt").exists()
    assert pod.wait(lambda: pod.status()["stop_ok"] == 1)


def test_rp_environment_is_sourced_and_sets_the_pod_id(make_pod, tmp_path):
    # Production path: the pod's env file supplies RUNPOD_POD_ID, and the stop targets it.
    (tmp_path / "rp_environment").write_text('export RUNPOD_POD_ID="frompodenv"\n')
    pod = make_pod(OK_STAGES)
    assert pod.wait(lambda: any(c.startswith("stop pod frompodenv") for c in pod.calls())), pod.calls()


def test_tests_never_read_the_hosts_rp_environment():
    # Rehearsal on a real pod, 29 Nov 2026: the host's /etc/rp_environment overrode
    # RUNPOD_POD_ID=testpod, so the fake stop went to the REAL pod's id.
    src = open(os.path.join(OPS, "podrun.sh")).read()
    assert "RP_ENV_FILE=${RP_ENV_FILE:-/etc/rp_environment}" in src
    assert ". /etc/rp_environment" not in src
    assert "RP_ENV_FILE=str(rp_env)" in open(__file__).read()


def test_success_waits_for_fetch_within_grace(make_pod):
    pod = make_pod(OK_STAGES, STOP_GRACE_S=30)
    assert pod.wait(lambda: (pod.rep / "DONE").exists())
    time.sleep(1.5)
    assert not pod.stopped(), "must give the operator the grace period to fetch"
    (pod.rep / "FETCHED").touch()
    assert pod.wait(pod.stopped, timeout=10)


def test_failure_uses_the_short_grace(make_pod):
    stages = """
run_stages() { stage env 30 0 step_bad; }
step_bad() { return 3; }
"""
    pod = make_pod(stages, STOP_GRACE_S=3600, FAIL_GRACE_S=1)
    assert pod.wait(pod.stopped, timeout=20), "a failed run must not idle for the long fetch window"


def test_cap_during_fetch_wait_is_not_a_failure(make_pod):
    import time as _t
    pod = make_pod(OK_STAGES, STOP_GRACE_S=3600, POD_START_EPOCH=str(int(_t.time())), RATE_USD_HR="3600", CAP_USD="8")
    assert pod.wait(pod.stopped, timeout=30)
    assert (pod.rep / "DONE").exists() and not (pod.rep / "FAILED").exists()


def test_stage_clock_stops_when_the_stage_ends(make_pod):
    stages = """
step_quick() { true; }
run_stages() { stage quick 7 0 step_quick; }
"""
    pod = make_pod(stages, STOP_GRACE_S=3600)
    assert pod.wait(lambda: (pod.rep / "DONE").exists() and pod.status().get("done") == 1)
    first = pod.status()["ts"]     # a heartbeat written while the stage ends can mix old and new; read a later one
    assert pod.wait(lambda: pod.status()["ts"] > first)
    st = pod.status()
    assert st["stage_started"] == 0 and st["stage_timeout"] == 7
    late = st["ts"] + 1000
    ev, _, _ = _ev(_st(late, stage="quick", stage_started=st["stage_started"], stage_timeout=7, done=1), late, {})
    assert not [k for _, k in _levels(ev) if k.startswith("overrun")]


def test_hanging_stop_command_counts_as_failed_and_is_retried(make_pod):
    stages = """
step_quick() { true; }
run_stages() { stage quick 30 0 step_quick; }
"""
    pod = make_pod(stages, FAKE_STOP_SLEEP=300, STOP_CMD_TIMEOUT_S=1)
    assert pod.wait(lambda: len([c for c in pod.calls() if c.startswith("stop pod")]) >= 2, timeout=30)
    assert "runpodctl stop FAILED" in (pod.rep / "progress.log").read_text()
    assert not (pod.rep / "STOP_OK").exists()


def test_status_reports_done_time_and_fetch_wait(make_pod):
    stages = """
step_quick() { true; }
run_stages() { stage quick 30 0 step_quick; }
"""
    pod = make_pod(stages, STOP_GRACE_S=3600)
    assert pod.wait(lambda: pod.status().get("done") == 1)
    st = pod.status()
    assert st["stop_grace_s"] == 3600 and abs(st["done_ts"] - st["ts"]) < 30


def test_pod_still_stops_without_a_working_timeout_binary(make_pod):
    pod = make_pod(OK_STAGES, TIMEOUT="/nonexistent/timeout")
    assert pod.wait(pod.stopped, timeout=30)


def test_failed_stop_after_an_idle_gpu_is_retried_before_the_cap(make_pod, tmp_path):
    stages = """
step_work() { kill -KILL "$(cat "$REP/run.pid")"; sleep 300; }   # main dies mid-stage (e.g. OOM)
run_stages() { stage work 600 1 step_work; }
"""
    (tmp_path / "gpu_util").write_text("0\n")
    pod = make_pod(stages, GPU_IDLE_S=2, FAKE_STOP_RC=1)
    assert pod.wait(lambda: len([c for c in pod.calls() if c.startswith("stop pod")]) >= 4, timeout=40)


# G1: the 28 Nov incident (first stage fails, pod must stop instead of idling)

def test_env_stage_failure_stops_pod_fast(make_pod):
    stages = """
step_env() { echo "ERROR: ResolutionImpossible" >&2; return 1; }
step_never() { touch "$REP/should_not_run"; }
run_stages() { stage env 60 0 step_env; stage later 60 0 step_never; }
"""
    t0 = time.time()
    pod = make_pod(stages)
    assert pod.wait(pod.stopped, timeout=15)
    assert time.time() - t0 < 15
    assert "stage env exit 1" in pod.failed() and "ResolutionImpossible" in pod.failed()
    assert not (pod.rep / "should_not_run").exists()


def test_allowed_nonzero_rc_continues(make_pod):
    stages = """
step_gen() { return 4; }
step_next() { touch "$REP/next_ran"; }
run_stages() { stage gen 30 0 step_gen 0,4; stage next 30 0 step_next; }
"""
    pod = make_pod(stages)
    assert pod.wait(lambda: (pod.rep / "DONE").exists())
    assert (pod.rep / "next_ran").exists()


def test_gate_exit_3_is_a_recorded_stop(make_pod):
    stages = """
step_gen() { echo "GATE FAILED: wildchat rate 0.05"; return 3; }
run_stages() { stage generate 30 1 step_gen 0,4; }
"""
    pod = make_pod(stages)
    assert pod.wait(pod.stopped)
    assert "stage generate exit 3" in pod.failed() and "GATE FAILED" in pod.failed()


# Stage timeouts

def test_stage_timeout_kills_and_stops(make_pod):
    stages = """
step_hang() { sleep 300; }
run_stages() { stage hang 2 0 step_hang; }
"""
    pod = make_pod(stages)
    assert pod.wait(pod.stopped, timeout=20)
    assert "timed out" in pod.failed()


# G2: spend cap measured from pod creation

def test_cap_from_pod_creation_kills_workload_and_stops(make_pod):
    # The pod was created 1 h ago at $2.19/h with a $2.20 cap, so ~16 s remain.
    stages = """
step_long() { sleep 300; }
run_stages() { stage long 600 0 step_long; }
"""
    pod = make_pod(stages, POD_START_EPOCH=int(time.time()) - 3600 + 2, CAP_USD="2.20")
    assert pod.wait(pod.stopped, timeout=40)
    assert "spend cap" in pod.failed()
    assert pod.wait(lambda: pod.proc.poll() is not None, timeout=15), "main must be killed"


def test_already_over_cap_never_runs_a_stage(make_pod):
    stages = """
step_a() { sleep 5; touch "$REP/ran"; }
run_stages() { stage a 60 0 step_a; }
"""
    pod = make_pod(stages, POD_START_EPOCH=int(time.time()) - 7200, CAP_USD="1")
    assert pod.wait(pod.stopped, timeout=15)
    assert "spend cap" in pod.failed()
    time.sleep(5)
    assert not (pod.rep / "ran").exists()


# G3: idle GPU

def test_idle_gpu_in_gpu_stage_stops(make_pod, tmp_path):
    (tmp_path / "gpu_util").write_text("0\n")
    stages = """
step_gen() { sleep 300; }
run_stages() { stage generate 600 1 step_gen; }
"""
    pod = make_pod(stages, GPU_IDLE_S=3)
    assert pod.wait(pod.stopped, timeout=20)
    assert "GPU idle" in pod.failed()


def test_stages_file_setting_M_keeps_guard_state(make_pod, tmp_path):
    (tmp_path / "gpu_util").write_text("0\n")
    stages = """
M=/nonexistent/models
step_gen() { sleep 300; }
run_stages() { stage generate 600 1 step_gen; }
"""
    pod = make_pod(stages, GPU_IDLE_S=3)
    assert pod.wait(pod.stopped, timeout=20)
    assert "GPU idle" in pod.failed()


def test_stage_functions_see_the_stages_files_own_M(make_pod):
    stages = """
M=/x/models
LATE=$M/wood
step_a() { echo "$M $LATE" > "$REP/seen"; }
run_stages() { stage a 60 0 step_a; }
"""
    pod = make_pod(stages)
    assert pod.wait(lambda: (pod.rep / "DONE").exists(), timeout=20)
    assert (pod.rep / "seen").read_text().split() == ["/x/models", "/x/models/wood"]


def test_idle_gpu_in_cpu_stage_is_fine(make_pod, tmp_path):
    (tmp_path / "gpu_util").write_text("0\n")
    stages = """
step_dl() { sleep 4; }
run_stages() { stage weights 60 0 step_dl; }
"""
    pod = make_pod(stages, GPU_IDLE_S=1)
    assert pod.wait(lambda: (pod.rep / "DONE").exists(), timeout=20)
    assert not pod.failed()


# G4: main process killed

def test_main_killed_guard_stops_pod(make_pod):
    stages = """
step_long() { sleep 300; }
run_stages() { stage long 600 0 step_long; }
"""
    pod = make_pod(stages)
    assert pod.wait(lambda: pod.status()["stage"] == "long")
    os.kill(pod.proc.pid, signal.SIGKILL)
    assert pod.wait(pod.stopped, timeout=15)
    assert "main process died in stage long" in pod.failed(), pod.failed()


# G5: the pod must be able to stop itself

def test_refuses_to_run_without_self_stop(make_pod):
    stages = """
step_a() { touch "$REP/ran"; }
run_stages() { stage a 60 0 step_a; }
"""
    pod = make_pod(stages, FAKE_GET_RC=1, FAKE_STOP_RC=1)
    assert pod.wait(lambda: pod.proc.poll() is not None, timeout=15)
    assert "SELF-STOP UNAVAILABLE" in pod.failed()
    assert not (pod.rep / "ran").exists()
    # The stop fails too, so status must say so for the monitor (G7).
    assert pod.wait(lambda: pod.status()["stop_failed"] == 1 or (pod.rep / "STOP_FAILED").exists())


def test_self_stop_can_be_waived_explicitly(make_pod):
    pod = make_pod(OK_STAGES, FAKE_GET_RC=1, REQUIRE_SELFSTOP=0)
    assert pod.wait(lambda: (pod.rep / "DONE").exists())


# G6: liveness by PID + heartbeat, never pgrep

def test_status_heartbeat_reports_live_then_dead(make_pod):
    stages = """
step_long() { sleep 300; }
run_stages() { stage long 600 0 step_long; }
"""
    pod = make_pod(stages, STOP_GRACE_S=0)
    assert pod.wait(lambda: pod.status()["stage"] == "long")
    s1 = pod.status()
    assert s1["main_alive"] == 1
    assert int((pod.rep / "run.pid").read_text()) == pod.proc.pid
    time.sleep(2.5)
    assert pod.status()["ts"] > s1["ts"], "heartbeat must advance"


# Shipping: the empty-file bug

def test_manifest_rejects_empty_and_modified_files(tmp_path):
    (tmp_path / "a.sh").write_text("echo hi\n")
    (tmp_path / "__init__.py").write_text("")
    lines = manifest.make(str(tmp_path))
    assert manifest.verify(str(tmp_path), lines) == []
    (tmp_path / "a.sh").write_text("")                       # what happened on 28 Nov
    assert any(e.startswith("empty: a.sh") for e in manifest.verify(str(tmp_path), lines))
    (tmp_path / "a.sh").write_text("echo HI\n")
    assert any("sha256 mismatch" in e for e in manifest.verify(str(tmp_path), lines))
    os.remove(tmp_path / "a.sh")
    assert any(e.startswith("missing") for e in manifest.verify(str(tmp_path), lines))
    assert manifest.verify(str(tmp_path), []) == ["manifest is empty"]


def test_manifest_cli_refuses_to_ship_empty_file(tmp_path):
    (tmp_path / "run.sh").write_text("")
    r = subprocess.run([sys.executable, os.path.join(OPS, "manifest.py"), "make", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "empty" in r.stderr


# Operator-side alarm rules

def _st(now, **kw):
    s = dict(ts=now, main_alive=1, stage="generate", stage_started=now - 60, stage_timeout=3600,
             stage_gpu=1, gpu_util=80, gpu_idle_s=0, heartbeat_s=30, pod_start=now - 3600,
             rate_usd_hr=2.19, cap_usd=10, done=0, failed="", stop_ok=0, stop_failed=0)
    s.update(kw)
    return s


OP = dict(pod_start=1_000_000 - 3600, rate=2.19, cap=10)


def _ev(st, now, mem, op=OP, **kw):
    return monitor_eval.evaluate(st, now, mem, op, **kw)


def _levels(ev):
    return [(lvl, key) for lvl, key, _ in ev]


def test_monitor_healthy_is_quiet_after_first_stage_event():
    now = 1_000_000
    ev, mem, term = _ev(_st(now), now, {})
    assert _levels(ev) == [("INFO", "stage:generate")] and not term
    ev, mem, term = _ev(_st(now + 60), now + 60, mem)
    assert ev == []


def test_monitor_dead_main_alarms_even_if_other_processes_live():
    now = 1_000_000
    ev, _, _ = _ev(_st(now, main_alive=0), now, {})
    assert ("ALARM", "main_dead") in _levels(ev)


def test_monitor_stale_heartbeat_alarms():
    now = 1_000_000
    ev, _, _ = _ev(_st(now - 1000), now, {})
    assert ("ALARM", "stale") in _levels(ev)


def test_monitor_failed_and_stop_failed_alarm():
    now = 1_000_000
    ev, _, _ = _ev(_st(now, failed="stage env exit 1", stop_failed=1), now, {})
    assert ("ALARM", "failed") in _levels(ev) and ("ALARM", "stop_failed") in _levels(ev)


def test_monitor_unreachable_escalates_and_repeats():
    now = 1_000_000
    mem = {"last": _st(now)}
    for i in range(1, 3):
        ev, mem, _ = _ev(None, now + i, mem)
        assert [l for l, _ in _levels(ev)] == ["WARN"]
    ev, mem, _ = _ev(None, now + 3, mem)
    assert ("ALARM", "unreachable") in _levels(ev)
    ev, mem, _ = _ev(None, now + 4, mem)
    assert ev == [], "no spam within the repeat window"
    ev, mem, _ = _ev(None, now + 3 + monitor_eval.REPEAT_ALARM_S, mem)
    assert ("ALARM", "unreachable") in _levels(ev), "persisting alarm must repeat"


def test_monitor_spend_warn_then_alarm():
    now = 1_000_000
    ev, _, _ = _ev(_st(now), now, {}, dict(OP, pod_start=now - int(3600 * 8.5 / 2.19)))
    assert ("WARN", "spend80") in _levels(ev)
    ev, _, _ = _ev(_st(now), now, {}, dict(OP, pod_start=now - int(3600 * 10.5 / 2.19)))
    assert ("ALARM", "over_cap") in _levels(ev)


def test_monitor_stage_overrun_alarms():
    now = 1_000_000
    ev, _, _ = _ev(_st(now, stage_started=now - 4000, stage_timeout=3600), now, {})
    assert ("ALARM", "overrun:generate") in _levels(ev)


def test_monitor_alarms_if_a_finished_pod_does_not_stop():
    now = 1_000_000
    ev, mem, _ = _ev(_st(now, done=1), now, {})
    assert not [l for l, _ in _levels(ev) if l == "ALARM"]
    late = now + 3600 + monitor_eval.DONE_STOP_MARGIN_S
    ev, _, _ = _ev(_st(late - 1, done=1), late - 1, mem)
    assert ("ALARM", "done_not_stopped") not in _levels(ev)
    ev, _, _ = _ev(_st(late, done=1), late, mem)
    assert ("ALARM", "done_not_stopped") in _levels(ev)
    ev, _, _ = _ev(_st(late, done=1, stop_ok=1), late, mem)
    assert ("ALARM", "done_not_stopped") not in _levels(ev)


def test_monitor_done_alarm_follows_the_pods_fetch_wait_and_done_time():
    now = 1_000_000
    # a longer fetch wait: no alarm while the pod is still waiting as designed
    _, mem, _ = _ev(_st(now, done=1, stop_grace_s=7200), now, {})
    t = now + 3600 + monitor_eval.DONE_STOP_MARGIN_S
    ev, _, _ = _ev(_st(t, done=1, stop_grace_s=7200), t, mem)
    assert ("ALARM", "done_not_stopped") not in _levels(ev)
    t = now + 7200 + monitor_eval.DONE_STOP_MARGIN_S
    ev, _, _ = _ev(_st(t, done=1, stop_grace_s=7200), t, mem)
    assert ("ALARM", "done_not_stopped") in _levels(ev)
    # a monitor started late measures from when DONE was written, not from when it first looked
    t = now + 3600 + monitor_eval.DONE_STOP_MARGIN_S
    ev, _, _ = _ev(_st(t, done=1, done_ts=now), t, {})
    assert ("ALARM", "done_not_stopped") in _levels(ev)
    # a done time in the future is ignored, and a huge claimed wait is capped
    ev, _, _ = _ev(_st(t, done=1, done_ts=t + 10**6), t, {})
    assert ("ALARM", "done_not_stopped") not in _levels(ev)
    t2 = now + monitor_eval.MAX_GRACE_S + monitor_eval.DONE_STOP_MARGIN_S
    ev, _, _ = _ev(_st(t2, done=1, done_ts=now, stop_grace_s=10**9), t2, {})
    assert ("ALARM", "done_not_stopped") in _levels(ev)


def test_monitor_terminal_after_stop():
    now = 1_000_000
    ev, mem, term = _ev(_st(now, done=1, stop_ok=1), now, {})
    assert not term and ("INFO", "done") in _levels(ev) and ("WARN", "stop_claimed") in _levels(ev)
    ev, mem, term = _ev(None, now + 60, mem, confirmed_stopped=True)
    assert term


# The real stages file must be importable without side effects and wire every stage.

def test_real_stages_file_defines_all_steps(tmp_path):
    f = os.path.join(REPL, "stages.sh")
    r = subprocess.run(["bash", "-c", f"REP={tmp_path}; . '{f}'; for s in step_env step_selftest step_weights "
                        "step_inputs step_generate step_detect step_package run_stages; do type -t $s; done; ls -A {tmp_path}"],
                       capture_output=True, text=True)
    assert r.stdout.split() == ["function"] * 8, r.stdout + r.stderr


def test_monitor_sh_end_to_end_alarms_and_exits(tmp_path):
    now = int(time.time())
    st = tmp_path / "status.json"
    st.write_text(json.dumps(_st(now, failed="stage env exit 1: ResolutionImpossible", stop_ok=1)))
    env = dict(os.environ, STATUS_CMD=f"cat {st}", STOP_CHECK_CMD="[ -s $ALARM_LOG ]", NOTIFY_CMD="", ALARM_LOG=str(tmp_path / "alarms.log"))
    r = subprocess.run(["bash", os.path.join(OPS, "monitor.sh"), "h", "1", "kh", str(int(time.time()) - 60), "2.19", "10", "1"], env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "ALARM RUN FAILED in stage generate" in r.stdout
    assert "monitor exiting" in r.stdout
    assert "RUN FAILED" in (tmp_path / "alarms.log").read_text()


def test_monitor_sh_unreachable_raises_alarm(tmp_path):
    env = dict(os.environ, STATUS_CMD="exit 255", NOTIFY_CMD="", ALARM_LOG=str(tmp_path / "alarms.log"))
    p = subprocess.Popen(["bash", os.path.join(OPS, "monitor.sh"), "h", "1", "kh", str(int(time.time()) - 60), "2.19", "10", "1"], env=env,
                         stdout=subprocess.PIPE, text=True)
    lines = []
    t0 = time.time()
    while time.time() - t0 < 20:
        line = p.stdout.readline()
        lines.append(line)
        if "ALARM" in line:
            break
    p.kill()
    assert any("ALARM pod unreachable for 3 polls" in l for l in lines), lines


def _stages_sh(tmp_path, body):
    f = os.path.join(REPL, "stages.sh")
    return subprocess.run(["bash", "-c", f"set -uo pipefail; REP={tmp_path}; . '{f}'; {body}"],
                          capture_output=True, text=True)


def test_detect_timeout_scales_with_the_label_count(tmp_path):
    # 1 Dec 2026: a fixed 3000 s cut detection off at 2,200 of 5,000 items (~1.35 s/item).
    (tmp_path / "labels.jsonl").write_text("{}\n" * 5000)
    r = _stages_sh(tmp_path, "detect_timeout; detect_timeout 100")
    full, small = map(int, r.stdout.split())
    assert full >= 5000 * 1.35 * 1.3, full          # at least 30% headroom over the measured rate
    assert small < full and small >= 1200


def test_run_stages_gives_detection_room_before_the_cap(tmp_path):
    """Drive the real run_stages with a stub `stage` and record each stage's timeout."""
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "a.jsonl").write_text("{}\n" * 5000)
    (tmp_path / "labels.jsonl").write_text("{}\n" * 5000)
    now = int(time.time())
    body = (f"CAP_END_EPOCH={now + 9 * 3600}; stage() {{ echo \"$1 $2\"; }}; run_stages; "
            "echo GEN_DEADLINE $GEN_DEADLINE")
    r = _stages_sh(tmp_path, body)
    got = dict(l.split() for l in r.stdout.splitlines())
    detect = int(got["detect"])
    assert detect >= 5000 * 1.35 * 1.3
    # generation stops early enough for the whole detection plus 30 min before the cap
    assert int(got["GEN_DEADLINE"]) + detect + 1800 <= now + 9 * 3600 + 5
    assert int(got["generate"]) >= 600


def test_generate_timeout_never_zero_when_the_deadline_has_passed(tmp_path):
    # GNU timeout treats 0 as "no limit"; a past deadline must still give a finite timeout.
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "a.jsonl").write_text("{}\n" * 5000)
    body = (f"CAP_END_EPOCH={int(time.time()) + 60}; stage() {{ echo \"$1 $2\"; }}; run_stages")
    got = dict(l.split() for l in _stages_sh(tmp_path, body).stdout.splitlines())
    assert int(got["generate"]) == 600


def test_detect_only_passes_require_complete(tmp_path):
    body = ("PY=echo; CODE=.; GEN_DEADLINE=0; DETECT_ONLY=1 step_generate; "
            "echo ---; DETECT_ONLY=0 step_generate")
    with_flag, without = _stages_sh(tmp_path, body).stdout.split("---")
    assert "--require-complete" in with_flag and "--require-complete" not in without


def test_launch_ships_labels_with_a_checksum_and_sets_detect_only():
    src = open(os.path.join(OPS, "launch.sh")).read()
    assert "sha256sum -c" in src and "labels.shipped" in src
    assert "DETECT_ONLY=$DETECT_ONLY" in src            # reaches podrun, and so every stage


def test_launch_does_not_ship_run_results():
    # Every phase's results folder starts with "results" (results/, results-run-*, results-monitor-*, ...).
    assert '"results*"' in open(os.path.join(OPS, "launch.sh")).read()


def test_threads_are_capped_by_default(tmp_path):
    # 3 Dec 2026: 256 visible CPUs on a 32-vCPU pod made detection ~8x slower.
    r = _stages_sh(tmp_path, "echo $OMP_NUM_THREADS $MKL_NUM_THREADS")
    assert r.stdout.split() == ["8", "8"], r.stdout + r.stderr


def test_detect_reads_the_chosen_model(tmp_path):
    body = "PY=echo; CODE=.; READ_MODEL={m} step_detect; echo rc=$?"
    base = _stages_sh(tmp_path, body.format(m="base")).stdout
    assert "/workspace/models/base" in base and "--direction-from" not in base
    # organism without the base direction: refuse, never refit on the organism
    org = _stages_sh(tmp_path, body.format(m="organism")).stdout
    assert "needs" in org and "rc=1" in org
    np_file = tmp_path / "sysprompt_base.npz"; np_file.write_bytes(b"x")
    org = _stages_sh(tmp_path, body.format(m="organism")).stdout
    assert "/workspace/models/organism" in org and f"--direction-from {tmp_path}/sysprompt_base.npz" in org
    bad = _stages_sh(tmp_path, body.format(m="other")).stdout
    assert "rc=1" in bad


def test_launch_ships_the_base_direction_for_an_organism_run():
    src = open(os.path.join(OPS, "launch.sh")).read()
    assert "sysprompt_base.shipped" in src and "READ_MODEL=$READ_MODEL" in src


def test_idle_gpu_after_a_forged_done_is_still_a_failure(make_pod, tmp_path):
    (tmp_path / "gpu_util").write_text("0\n")
    stages = """
step_work() { touch "$REP/DONE"; sleep 300; }
run_stages() { stage work 600 1 step_work; }
"""
    pod = make_pod(stages, GPU_IDLE_S=3)
    assert pod.wait(pod.stopped, timeout=20)
    assert "GPU idle" in pod.failed()


def test_cap_with_a_forged_done_mid_stage_is_a_failure(make_pod):
    import time as _t
    stages = """
step_work() { touch "$REP/DONE"; sleep 300; }
run_stages() { stage work 600 0 step_work; }
"""
    pod = make_pod(stages, POD_START_EPOCH=str(int(_t.time())), RATE_USD_HR="3600", CAP_USD="4")
    assert pod.wait(pod.stopped, timeout=30)
    assert "spend cap" in pod.failed()
