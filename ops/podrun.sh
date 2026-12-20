#!/usr/bin/env bash
# podrun.sh: safety layer for unattended GPU runs on a RunPod pod.
#
#   podrun.sh STAGES_FILE
#
# STAGES_FILE defines step_* functions and run_stages(), which calls
#     stage NAME TIMEOUT_S GPU(0|1) FUNC [OK_RCS, comma-separated, default 0]
#
# Guarantees, each covered by tests/test_ops.py. They exist because of the incident
# on 28 Nov 2026: a pip conflict killed the run in minute 1, the pod sat idle for 5 h,
# and nothing noticed.
#   G1 Any stage failure, timeout or crash writes FAILED (with the reason) and the pod
#      stops itself after STOP_GRACE_S (time to fetch logs).
#   G2 Spend cap: measured from POD CREATION (POD_START_EPOCH, RATE_USD_HR, CAP_USD),
#      not script start. At the cap, kill the workload and stop the pod immediately.
#   G3 A GPU stage at 0% utilisation for GPU_IDLE_S fails and stops the pod.
#   G4 If the main process dies (kill -9, OOM), the guard notices and stops the pod.
#   G5 Before any stage runs, the pod must be able to stop itself: runpodctl must
#      read this pod. Otherwise refuse to run (REQUIRE_SELFSTOP=1).
#   G6 status.json is rewritten every HEARTBEAT_S, so the operator's monitor tells a dead
#      run from a live one by heartbeat age and PIDs, never by pgrep on a name.
#   G7 A FAILED stop (runpodctl refused or hung) is retried every heartbeat and shown in
#      status.json (stop_failed=1) so the monitor alarms.
# Limit: stages run as root in the same container, so a hostile package could still kill the
# guard or read the key from runpodctl's config. ops/monitor.sh, on the operator's machine with
# the operator's own numbers, is the check that does not depend on the pod.
set -uo pipefail
STAGES_FILE=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
# RunPod's own variables (RUNPOD_POD_ID, the pod-scoped API key). RP_ENV_FILE exists for the
# tests only: on a real pod this file overrides the caller's RUNPOD_POD_ID, so a test run on a
# pod would otherwise target the real pod (found by the Linux rehearsal, 29 Nov 2026).
RP_ENV_FILE=${RP_ENV_FILE:-/etc/rp_environment}
[ -f "$RP_ENV_FILE" ] && { set +u; . "$RP_ENV_FILE"; set -u; }

export REP=${REP:?REP must be set}
RUNPODCTL=${RUNPODCTL:-runpodctl}
NVSMI=${NVSMI:-nvidia-smi}
TIMEOUT=${TIMEOUT:-timeout}
HEARTBEAT_S=${HEARTBEAT_S:-30}
STOP_GRACE_S=${STOP_GRACE_S:-3600}   # after a complete run: time to fetch results.tgz
FAIL_GRACE_S=${FAIL_GRACE_S:-600}    # after a failure: time to read the logs
GPU_IDLE_S=${GPU_IDLE_S:-1200}
REQUIRE_SELFSTOP=${REQUIRE_SELFSTOP:-1}
STOP_CMD_TIMEOUT_S=${STOP_CMD_TIMEOUT_S:-60}   # a stop command that hangs counts as a failed stop
# The self-stop must not depend on the timeout binary: if it is missing or too old, stop without it.
STOP_TIMEOUT_OK=0; "$TIMEOUT" --kill-after=1 5 true >/dev/null 2>&1 && STOP_TIMEOUT_OK=1
: "${POD_START_EPOCH:?}" "${RATE_USD_HR:?}" "${CAP_USD:?}" "${RUNPOD_POD_ID:?}"
export CAP_END_EPOCH=$(awk -v s="$POD_START_EPOCH" -v c="$CAP_USD" -v r="$RATE_USD_HR" 'BEGIN{printf "%d", s + c/r*3600}')
export RUNPODCTL NVSMI POD_START_EPOCH RATE_USD_HR CAP_USD RUNPOD_POD_ID
# The stop key stays a shell variable of this process; stages (third-party code) never inherit it.
STOP_KEY=${RUNPOD_STOP_KEY:-}; unset RUNPOD_STOP_KEY

M=$REP/.podrun
mkdir -p "$REP" "$M"
MAIN=$$
echo "$MAIN" > "$REP/run.pid"
echo none > "$M/stage"; echo 0 > "$M/stage_started"; echo 0 > "$M/stage_timeout"; echo 0 > "$M/stage_gpu"

now() { date +%s; }
log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$REP/progress.log"; }
# runpodctl errors can contain the key, and progress.log leaves the pod in results.tgz.
redact() { sed -E 's/(api_?[kK]ey=|Bearer )[^&" ]+/\1REDACTED/g; s/rpa_[A-Za-z0-9]+/REDACTED/g'; }
clean() { tr '\n"\\' '   ' | cut -c1-300; }

# The first writer wins, so the earliest cause is the one recorded.
mark_failed() {
  mkdir "$M/faillock" 2>/dev/null || return 1
  echo "$1" | clean > "$REP/FAILED"
  log "FAILED: $1"
  return 0
}

stop_cmd() {
  if [ "$STOP_TIMEOUT_OK" = 1 ]; then "$TIMEOUT" --kill-after=10 "$STOP_CMD_TIMEOUT_S" "$RUNPODCTL" stop pod "$RUNPOD_POD_ID"
  else "$RUNPODCTL" stop pod "$RUNPOD_POD_ID"; fi
}

stop_pod() {  # idempotent across processes
  if ! mkdir "$M/stoplock" 2>/dev/null; then
    [ -d "$M/stoplock" ] && return 2       # another process is stopping the pod: no attempt made
    log "could not take the stop lock; stopping anyway"
  fi
  log "stopping pod: $1"
  if stop_cmd 2>&1 | redact >> "$REP/progress.log"; then
    touch "$REP/STOP_OK"; rm -f "$REP/STOP_FAILED"
  else
    touch "$REP/STOP_FAILED"
    log "ALARM: runpodctl stop FAILED. Stop pod $RUNPOD_POD_ID in the console NOW"
  fi
}

kill_stage() {
  local p; p=$(cat "$M/stage_pid" 2>/dev/null || true)
  [ -n "$p" ] || return 0
  kill -TERM "$p" 2>/dev/null || return 0
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$p" 2>/dev/null || true
}

write_status() {  # $1 main_alive  $2 gpu_util  $3 gpu_idle_s
  local t f spend; t=$(now)
  spend=$(awk -v s="$POD_START_EPOCH" -v r="$RATE_USD_HR" -v t="$t" 'BEGIN{printf "%.2f", (t-s)/3600*r}')
  f=$(cat "$REP/FAILED" 2>/dev/null | clean || true)
  b() { [ -e "$1" ] && echo 1 || echo 0; }
  n() { local v; v=$(cat "$1" 2>/dev/null); case $v in ''|*[!0-9]*) echo 0;; *) echo "$v";; esac; }
  cat > "$M/status.tmp" <<EOF
{"ts": $t, "run_pid": $MAIN, "main_alive": $1, "guard_pid": ${GUARD_PID:-0},
 "stage": "$(cat "$M/stage")", "stage_started": $(n "$M/stage_started"),
 "stage_timeout": $(n "$M/stage_timeout"), "stage_gpu": $(n "$M/stage_gpu"),
 "gpu_util": $2, "gpu_idle_s": $3, "heartbeat_s": $HEARTBEAT_S,
 "pod_start": $POD_START_EPOCH, "rate_usd_hr": $RATE_USD_HR, "cap_usd": $CAP_USD,
 "cap_end": $CAP_END_EPOCH, "spend_est": $spend,
 "done": $(b "$REP/DONE"), "done_ts": $( [ -e "$REP/DONE" ] && date -r "$REP/DONE" +%s 2>/dev/null || echo 0),
 "stop_grace_s": $STOP_GRACE_S, "failed": "$f", "fetched": $(b "$REP/FETCHED"),
 "stop_ok": $(b "$REP/STOP_OK"), "stop_failed": $(b "$REP/STOP_FAILED")}
EOF
  mv "$M/status.tmp" "$REP/status.json"
}

# A stop skipped on the lock is not an attempt, so it must not hold back the G7 retry.
try_stop() { stop_pod "$1"; [ $? = 2 ] || tried=1; }

guard() {
  local idle_since="" t alive gpu reason idle tried
  while :; do
    t=$(now); alive=1; kill -0 "$MAIN" 2>/dev/null || alive=0
    # A killed process stays a zombie until reaped, and kill -0 still succeeds on it.
    case $(ps -o stat= -p "$MAIN" 2>/dev/null) in Z*) alive=0;; esac
    gpu=$("$NVSMI" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    gpu=${gpu:--1}
    if [ "$(cat "$M/stage_gpu")" = 1 ] && [ "$gpu" = 0 ]; then idle_since=${idle_since:-$t}; else idle_since=""; fi
    idle=0; [ -n "$idle_since" ] && idle=$((t - idle_since))
    write_status "$alive" "$gpu" "$idle"
    # Marker files can be written by the workload, so they never switch the cap off: past the
    # cap the stop is issued every heartbeat, whatever the markers and locks say.
    if [ "$t" -ge "$CAP_END_EPOCH" ] && [ -e "$M/stoplock" ]; then
      rm -rf "$M/stoplock"; kill_stage
    fi
    if [ -f "$REP/STOP_OK" ] && [ "$t" -lt "$CAP_END_EPOCH" ]; then sleep "$HEARTBEAT_S"; continue; fi

    reason=""; tried=0
    if [ "$t" -ge "$CAP_END_EPOCH" ]; then reason="spend cap reached (\$$CAP_USD from pod creation)"
    elif [ "$idle" -ge "$GPU_IDLE_S" ] && [ -n "$idle_since" ]; then reason="GPU idle ${idle}s in stage $(cat "$M/stage")"
    elif [ "$alive" = 0 ] && [ ! -f "$REP/DONE" ] && [ ! -f "$REP/FAILED" ]; then reason="main process died in stage $(cat "$M/stage")"
    fi
    # A finished run (DONE, and no stage running: a stage could write DONE itself): the cap only ends the fetch wait.
    if [ "$t" -ge "$CAP_END_EPOCH" ] && [ -f "$REP/DONE" ] && [ ! -f "$M/stage_pid" ]; then
      touch "$M/guard_kill"
      try_stop "$reason after the run completed"
    elif [ -n "$reason" ]; then
      touch "$M/guard_kill"
      mark_failed "$reason" || true
      kill_stage
      kill -TERM "$MAIN" 2>/dev/null || true
      try_stop "$reason"
    elif [ "$alive" = 0 ] && [ ! -d "$M/stoplock" ]; then
      try_stop "main exited without stopping the pod"
    fi
    if [ -f "$REP/STOP_FAILED" ] && [ "$tried" = 0 ]; then  # G7: keep trying, one attempt per heartbeat
      rm -f "$REP/STOP_FAILED"; rmdir "$M/stoplock" 2>/dev/null; stop_pod "retry"
    fi
    sleep "$HEARTBEAT_S"
  done
}

finish_wait() {  # give the operator time to fetch results/logs, then stop; the guard's cap still applies
  local t0 g end; t0=$(now); g=$STOP_GRACE_S
  if [ -f "$REP/FAILED" ] && [ "$FAIL_GRACE_S" -lt "$g" ]; then g=$FAIL_GRACE_S; fi
  end=$(( t0 + g )); [ "$end" -gt "$CAP_END_EPOCH" ] && end=$CAP_END_EPOCH
  log "waiting up to $(( end - t0 ))s for FETCHED (until $(date -u -d "@$end" +%H:%M 2>/dev/null || echo "$end") UTC; the spend cap ends it sooner)"
  while [ ! -f "$REP/FETCHED" ] && [ ! -d "$M/stoplock" ] && [ $(( $(now) - t0 )) -lt "$g" ]; do sleep 1; done
  stop_pod "$( [ -f "$REP/FAILED" ] && cat "$REP/FAILED" || echo "run complete" )"
}

on_exit() {
  local rc=$?
  [ -f "$M/guard_kill" ] && exit "$rc"   # the guard is already stopping the pod
  if [ ! -f "$REP/DONE" ] && [ ! -f "$REP/FAILED" ]; then
    mark_failed "podrun exited unexpectedly (rc $rc) in stage $(cat "$M/stage")" || true
  fi
  [ -d "$M/stoplock" ] || finish_wait
}

# stage NAME TIMEOUT_S GPU FUNC [OK_RCS]
stage() {
  local name=$1 to=$2 gpu=$3 func=$4 ok=${5:-0} rc tail
  [ -f "$REP/FAILED" ] && return 1
  kill -0 "$GUARD_PID" 2>/dev/null || { mark_failed "guard process died before stage $name"; exit 1; }
  echo "$name" > "$M/stage"; now > "$M/stage_started"; echo "$to" > "$M/stage_timeout"; echo "$gpu" > "$M/stage_gpu"
  log "stage $name: start (timeout ${to}s, gpu=$gpu)"
  env -u RUNPOD_STOP_KEY -u RUNPOD_API_KEY "$TIMEOUT" --kill-after=30 "$to" bash -c "set -uo pipefail; . '$STAGES_FILE'; $func" >> "$REP/stage_$name.log" 2>&1 &
  echo $! > "$M/stage_pid"
  wait $!; rc=$?
  rm -f "$M/stage_pid"; echo 0 > "$M/stage_gpu"
  echo 0 > "$M/stage_started"   # the clock stops with the stage, so the fetch wait is not reported as an overrun
  case ",$ok," in *",$rc,"*) log "stage $name: ok (exit $rc)"; STAGE_RC=$rc; return 0;; esac
  tail=$(tail -3 "$REP/stage_$name.log" 2>/dev/null | clean)
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then mark_failed "stage $name timed out after ${to}s: $tail" || true
  else mark_failed "stage $name exit $rc: $tail" || true; fi
  exit 1
}

trap on_exit EXIT
guard & GUARD_PID=$!
echo "$GUARD_PID" > "$REP/guard.pid"
log "podrun start: pod $RUNPOD_POD_ID, cap \$$CAP_USD at $(date -u -d "@$CAP_END_EPOCH" +%H:%M 2>/dev/null || date -u -r "$CAP_END_EPOCH" +%H:%M) UTC"

# G5: refuse to run unattended unless the pod can stop itself.
[ -n "$STOP_KEY" ] && "$RUNPODCTL" config --apiKey "$STOP_KEY" >/dev/null 2>&1
if ! "$RUNPODCTL" get pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
  if [ "$REQUIRE_SELFSTOP" = 1 ]; then
    mark_failed "SELF-STOP UNAVAILABLE: runpodctl cannot read this pod, so it could not stop itself. Refusing to run unattended."
    STOP_GRACE_S=0; exit 2
  fi
  log "WARNING: self-stop unavailable and REQUIRE_SELFSTOP=0; the operator's monitor is the only guard"
fi

PODRUN_M=$M
. "$STAGES_FILE"
M=$PODRUN_M   # a stages file may set its own M (05-steering: the model folder); the guard reads this one
run_stages
touch "$REP/DONE"
log "all stages complete"
exit 0
