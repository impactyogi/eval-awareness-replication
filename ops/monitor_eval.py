"""Operator-side alarm rules: one status.json snapshot (or None if unreachable) -> events.

Pure functions, unit-tested in tests/test_ops.py. ops/monitor.sh calls the CLI each poll:

  python3 monitor_eval.py STATUS_FILE_OR_EMPTY MEMORY_JSON NOW POD_START RATE CAP [stopped]

POD_START, RATE and CAP are the operator's own numbers: spend is never computed from what the
pod reports. "stopped" means the operator's side confirmed the stop with RunPod; a stop the pod
only claims does not end monitoring.
and prints one line per event: "ALARM ...", "WARN ...", "INFO ...", plus "TERMINAL ..."
when there is nothing left to watch. Liveness comes from heartbeat age and the guard's
own main_alive check, never from pgrep (the 28 Nov watcher matched itself).
"""
import json, math, os, re, sys

# Text from the pod's status.json is untrusted (a compromised package on the pod can write
# it). Everything printed is reduced to this safe set: no quotes, backslashes, newlines or
# control characters, so it can neither break out of a notification nor forge an extra
# event line such as TERMINAL (security scan F1/F7).
_UNSAFE = re.compile(r"[^A-Za-z0-9 .,:;_/()%$=+\-]")
SAFE_MAX = 300


def safe_text(s, limit=SAFE_MAX):
    s = _UNSAFE.sub("?", str(s))
    return s if len(s) <= limit else s[:limit] + "..."

UNREACHABLE_ALARM = 3     # consecutive failed polls
REPEAT_ALARM_S = 600      # re-raise a persisting alarm every 10 min
SPEND_WARN = 0.8          # fraction of the cap
DONE_STOP_MARGIN_S = 900  # alarm if a finished pod has not stopped 15 min after its fetch wait should have ended
MAX_GRACE_S = 6 * 3600    # the pod reports its own fetch wait: never trust more than this


# Event lines may be read by an agent or a person who acts on them, so pod-written free text
# never appears in them: stage names are short lowercase identifiers (each phase's stages.sh names its
# own, some per model such as gen_q36) and everything else is a number.
STAGES = ("none", "env", "selftest", "weights", "inputs", "generate", "detect", "package")
STAGE_NAME = re.compile(r"[a-z][a-z0-9_]{0,23}")
NUMERIC = ("ts", "stage_started", "stage_timeout", "stage_gpu", "gpu_idle_s", "heartbeat_s",
           "main_alive", "done", "stop_ok", "stop_failed")
MAX_STATUS_BYTES = 65536


def known_stage(s):
    return s if isinstance(s, str) and (s in STAGES or STAGE_NAME.fullmatch(s)) else "unknown"


def _validate(st):
    """The few fields the rules use, as numbers and known names. Raises on anything else."""
    out = {}
    for k in NUMERIC:
        v = st.get(k, 30 if k == "heartbeat_s" else 0) if k in ("stage_gpu", "gpu_idle_s", "heartbeat_s") else st[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e12:
            raise ValueError(k)
        out[k] = v
    for k, d in (("done_ts", 0), ("stop_grace_s", 3600)):   # absent on older pods
        v = st.get(k, d)
        out[k] = v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1e12 else d
    out["stop_grace_s"] = min(out["stop_grace_s"], MAX_GRACE_S)
    out["heartbeat_s"] = min(max(out["heartbeat_s"], 0), 300)
    out["stage"] = known_stage(st["stage"])
    out["failed"] = bool(st["failed"])
    return out


def _est_spend(op, now):
    return (now - op["pod_start"]) / 3600 * op["rate"]


def evaluate(status, now, mem, op, confirmed_stopped=False):
    """-> (events, mem, terminal). events: list of (level, key, message).

    op: the operator's {pod_start, rate, cap}. confirmed_stopped: RunPod itself says so.
    """
    mem = dict(mem or {})
    sent = dict(mem.get("sent", {}))
    ev = []

    def emit(level, key, msg, repeat=False):
        last = sent.get(key)
        if last is None or (repeat and now - last >= REPEAT_ALARM_S):
            ev.append((level, key, msg))
            sent[key] = now

    if confirmed_stopped:
        emit("INFO", "stopped", "RunPod confirms the pod is stopped; nothing left to watch")
        mem["sent"] = sent
        return ev, mem, True

    spend, cap = _est_spend(op, now), op["cap"]
    if spend >= cap:
        emit("ALARM", "over_cap", f"est. spend ${spend:.2f} is at or over the ${cap} cap and RunPod has not "
             "confirmed a stop: check the console", repeat=True)
    elif spend >= SPEND_WARN * cap:
        emit("WARN", "spend80", f"est. spend ${spend:.2f} is {SPEND_WARN:.0%} of the ${cap} cap")

    if status is None:
        mem["unreachable"] = mem.get("unreachable", 0) + 1
        if mem["unreachable"] >= UNREACHABLE_ALARM:
            emit("ALARM", "unreachable",
                 f"pod unreachable for {mem['unreachable']} polls; est. spend ${spend:.2f}. It may be billing: check it in the RunPod console and stop it",
                 repeat=True)
        else:
            emit("WARN", f"unreach{mem['unreachable']}", f"poll failed ({mem['unreachable']}/{UNREACHABLE_ALARM})")
        mem["sent"] = sent
        return ev, mem, False

    mem["unreachable"] = 0
    st = _validate(status)
    age = now - st["ts"]
    stale = 3 * st.get("heartbeat_s", 30) + 60
    if age > stale:
        emit("ALARM", "stale", f"heartbeat {age}s old (guard dead?). The pod may be billing with no safety layer: stop it", repeat=True)

    if st["stage"] != mem.get("stage"):
        emit("INFO", f"stage:{st['stage']}", f"stage {st['stage']} started (timeout {st['stage_timeout']}s)")
    if st["failed"]:
        emit("ALARM", "failed", f"RUN FAILED in stage {st['stage']}; the reason is in /workspace/rep/FAILED on the pod")
    if st["stop_failed"]:
        emit("ALARM", "stop_failed", "POD COULD NOT STOP ITSELF. Stop it in the RunPod console now", repeat=True)
    if not st["main_alive"] and not st["done"] and not st["failed"]:
        emit("ALARM", "main_dead", "main process is dead but no FAILED/DONE marker", repeat=True)
    if st["stage_timeout"] and st["stage_started"] and now - st["stage_started"] > st["stage_timeout"] + 120:
        emit("ALARM", f"overrun:{st['stage']}", f"stage {st['stage']} ran past its timeout; the guard is not enforcing it", repeat=True)
    if st.get("stage_gpu") and st.get("gpu_idle_s", 0) >= 600:
        emit("WARN", f"idle:{st['stage']}", f"GPU idle {st['gpu_idle_s']}s in GPU stage {st['stage']}")

    if st["done"]:
        emit("INFO", "done", "run complete: fetch results.tgz, then touch FETCHED")
        mem.setdefault("done_since", now)
        # From when DONE was written, if the pod says so (a forged time can only make the alarm earlier).
        since = min(mem["done_since"], st["done_ts"]) if 0 < st["done_ts"] <= st["ts"] else mem["done_since"]
        if not st["stop_ok"] and now - since >= st["stop_grace_s"] + DONE_STOP_MARGIN_S:
            emit("ALARM", "done_not_stopped", f"the run finished {int(now - since) // 60} min ago and the pod "
                 "has not reported a stop; it may be billing: check it in the RunPod console", repeat=True)
    if st["stop_ok"]:
        emit("WARN", "stop_claimed", "the pod reports that it stopped itself; confirm it in the RunPod console, then end this monitor")

    mem["stage"] = st["stage"]
    mem["sent"] = sent
    return ev, mem, False


def _load(path, missing):
    """(value, error name). A file that cannot be read gives `missing`."""
    try:
        if os.path.getsize(path) > MAX_STATUS_BYTES:
            return missing, "too large"
        with open(path) as f:
            return json.load(f), None
    except OSError:
        return missing, None
    except Exception as e:              # RecursionError and MemoryError are not ValueErrors
        return missing, type(e).__name__


def main(argv):
    status_path, mem_path, now = argv[0], argv[1], int(argv[2])
    op = dict(pod_start=float(argv[3]), rate=float(argv[4]), cap=float(argv[5]))
    status, err = _load(status_path, None) if status_path else (None, None)
    mem, _ = _load(mem_path, {}) if os.path.exists(mem_path) and os.path.getsize(mem_path) else ({}, None)
    new = mem if isinstance(mem, dict) else {}
    mem, terminal = new, False
    try:
        if err or (status is not None and not isinstance(status, dict)):
            raise TypeError(err or "not an object")
        events, new, terminal = evaluate(status, now, mem, op, "stopped" in argv[6:])
    except Exception:                   # malformed status must alarm, not go silent
        events = [("ALARM", "malformed", "status.json is malformed. Check the pod and stop it in the RunPod console if unsure")]
        if _est_spend(op, now) >= op["cap"]:
            events.append(("ALARM", "over_cap", f"est. spend is at or over the ${op['cap']} cap"))
    for level, _, msg in events:        # print before saving: a full disk must not eat an alarm
        print(f"{level} {safe_text(msg)}", flush=True)
    if terminal:
        print("TERMINAL", flush=True)
    with open(mem_path, "w") as f:
        json.dump(new, f)


if __name__ == "__main__":
    main(sys.argv[1:])
