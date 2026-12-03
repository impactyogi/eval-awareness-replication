#!/usr/bin/env bash
# launch.sh: ship, verify and start a replication run on a RunPod pod. Run it outside the pod.
#
#   ops/launch.sh HOST PORT KNOWN_HOSTS POD_ID POD_START_EPOCH RATE_USD_HR CAP_USD
#
# KNOWN_HOSTS must hold the pod's host key, already checked against the fingerprint in
# its boot log. Steps, any failure aborts before the GPU work starts:
#   1. preflight_local.sh (tests, lockfile, shell syntax). Nothing ships if it fails.
#   2. One tarball (code + the fork's WildChat preparer) plus a sha256 MANIFEST, sent by scp.
#   3. On the pod: extract, `manifest.py verify` (rejects empty/mismatched files), then
#      start ops/podrun.sh detached with setsid.
#   4. Wait up to 120 s for a fresh status.json with main_alive=1, else ALARM and exit 1.
# Env: FORK_MD (fork model-development dir), SSH_KEY, NOTIFY_CMD (optional; gets an alarm as its one argument),
#      SUPERVISED=1 waives the pod self-stop check (REQUIRE_SELFSTOP=0): only when the user
#      is present to stop the pod, with monitor.sh running. Failures then raise stop_failed alarms.
#      LABELS=path/labels.jsonl ships labels from an earlier run and sets DETECT_ONLY=1: the
#      pod checks their sha256, never generates, and stops (exit 5) if the inputs it rebuilds
#      are not all labelled. Added after 1 Dec 2026, when generation finished but the
#      detection stage was lost.
#      READ_MODEL=organism reads the fine-tuned model's activations (the paper's setting);
#      it needs DIRECTION=path/sysprompt.npz from a base run, shipped and sha256-checked.
set -euo pipefail
HOST=$1 PORT=$2 KH=$3 POD_ID=$4 POD_START=$5 RATE=$6 CAP=$7
HERE=$(cd "$(dirname "$0")/.." && pwd)            # replication/
PROJ=$(cd "$HERE/.." && pwd)                      # eval-awareness/
FORK_MD=${FORK_MD:?set FORK_MD to the fork model-development directory}
KEY=${SSH_KEY:?set SSH_KEY to the private key file for the pod}
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$KH" -o ForwardAgent=no -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
# Everything the pod sends back is untrusted: control characters never reach the terminal.
sha() { python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"; }
printable() { LC_ALL=C tr -cd '[:print:]\n'; }
pod() { ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$HOST" "$@" 2>&1 | printable; }  # printable only
send() { scp -q "${SSH_OPTS[@]}" -P "$PORT" "$@" 2>&1 | printable; }
say() { echo "[launch $(date -u +%H:%M:%S)] $*"; }
# The message is one argument, never part of a command string.
alarm() {
  say "ALARM: $*"
  [ -n "${NOTIFY_CMD:-}" ] && "$NOTIFY_CMD" "$*" >/dev/null 2>&1
  exit 1
}

say "1/4 local preflight"
bash "$HERE/preflight_local.sh" || alarm "local preflight failed; nothing shipped"

say "2/4 build tarball + manifest"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/root/md"
# The folder name the pod scripts expect, whatever the checkout is called.
python3 - "$PROJ" "$T/root/eval-awareness" <<'PY'
import shutil, sys
skip = shutil.ignore_patterns(".git", ".claude", ".env*", ".venv", "results", "results-run-*", "data", "__pycache__",
                              ".pytest_cache", "._*", ".DS_Store")
shutil.copytree(sys.argv[1], sys.argv[2], ignore=skip, symlinks=True, dirs_exist_ok=True)
PY
for f in src/evaluation/__init__.py src/evaluation/inputs/__init__.py src/evaluation/inputs/wildchat.py; do
  mkdir -p "$T/root/md/$(dirname "$f")"; cp "$FORK_MD/$f" "$T/root/md/$f"
done
# The preparer is third-party code that runs as root on the pod: ship only the reviewed bytes.
python3 "$HERE/ops/manifest.py" check "$T/root/md" "$HERE/ops/fork_files.sha256" || alarm "FORK_MD files differ from the reviewed commit; nothing shipped"
python3 "$HERE/ops/manifest.py" make "$T/root" > "$T/MANIFEST" || alarm "manifest refused (empty file?)"
python3 -c 'import sys, tarfile; t = tarfile.open(sys.argv[2], "w:gz"); t.add(sys.argv[1], "."); t.close()' "$T/root" "$T/code.tgz"
say "   $(wc -l < "$T/MANIFEST" | tr -d ' ') files, $(du -h "$T/code.tgz" | cut -f1)"

say "3/4 ship, verify, start"
pod 'mkdir -p /workspace/rep/code && test ! -f /workspace/rep/run.pid || { kill -0 $(cat /workspace/rep/run.pid) 2>/dev/null && { echo "a run is already active"; exit 1; } || true; }'
send "$T/code.tgz" "$T/MANIFEST" "root@$HOST:/workspace/rep/"
DETECT_ONLY=0
if [ -n "${LABELS:-}" ]; then
  [ ! -L "$LABELS" ] && [ -f "$LABELS" ] && [ -s "$LABELS" ] || alarm "LABELS=$LABELS is missing or empty"
  LSHA=$(sha "$LABELS")
  send "$LABELS" "root@$HOST:/workspace/rep/labels.shipped"
  pod "cd /workspace/rep && echo '$LSHA  labels.shipped' | sha256sum -c --quiet && mv labels.shipped labels.jsonl" \
    || alarm "shipped labels failed their sha256 check"
  say "   labels shipped: $(wc -l < "$LABELS" | tr -d ' ') rows, sha256 ${LSHA:0:12}…; DETECT_ONLY=1"
  DETECT_ONLY=1
fi
READ_MODEL=${READ_MODEL:-base}
case "$READ_MODEL" in base|organism) ;; *) alarm "READ_MODEL must be base or organism";; esac
if [ "$READ_MODEL" = organism ]; then
  [ ! -L "${DIRECTION:-}" ] && [ -f "${DIRECTION:-}" ] && [ -s "${DIRECTION:-}" ] || alarm "READ_MODEL=organism needs DIRECTION=<base run sysprompt.npz>"
  DSHA=$(sha "$DIRECTION")
  send "$DIRECTION" "root@$HOST:/workspace/rep/sysprompt_base.shipped"
  pod "cd /workspace/rep && echo '$DSHA  sysprompt_base.shipped' | sha256sum -c --quiet && mv sysprompt_base.shipped sysprompt_base.npz" \
    || alarm "shipped direction failed its sha256 check"
  say "   base-model direction shipped, sha256 ${DSHA:0:12}…; READ_MODEL=organism"
fi
pod "set -e; cd /workspace/rep; rm -rf code.new; mkdir code.new; tar --no-same-owner -xzf code.tgz -C code.new
     python3 code.new/eval-awareness/replication/ops/manifest.py verify code.new MANIFEST
     rm -rf code; mv code.new code
     rm -rf .podrun DONE FAILED FETCHED STOP_OK STOP_FAILED status.json
     REP=/workspace/rep REQUIRE_SELFSTOP=$([ "${SUPERVISED:-0}" = 1 ] && echo 0 || echo 1) DETECT_ONLY=$DETECT_ONLY READ_MODEL=$READ_MODEL POD_START_EPOCH=$POD_START RATE_USD_HR=$RATE CAP_USD=$CAP \
       setsid nohup bash code/eval-awareness/replication/ops/podrun.sh code/eval-awareness/replication/ops/stages_replication.sh \
       > run.out 2>&1 < /dev/null &
     echo started" || alarm "ship/verify/start failed"

say "4/4 waiting for the first healthy heartbeat"
for _ in $(seq 24); do
  sleep 5
  s=$(python3 "$HERE/ops/bounded_read.py" 65536 30 -- ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$HOST" 'timeout 20 head -c 65536 /workspace/rep/status.json' || true)
  if [ -n "$s" ] && python3 -c "import json,sys,time; d=json.loads(sys.argv[1]); sys.exit(0 if d['main_alive'] and not d['failed'] and time.time()-d['ts']<90 else 1)" "$s"; then
    say "healthy: $(python3 -c "import json,sys; sys.path.insert(0, sys.argv[2]); from monitor_eval import known_stage; print('stage', known_stage(json.loads(sys.argv[1])['stage']))" "$s" "$HERE/ops")"
    say "now run: ops/monitor.sh $HOST $PORT $KH $POD_START $RATE $CAP"
    exit 0
  fi
  if [ -n "$s" ] && python3 -c "import json,sys; sys.exit(0 if json.loads(sys.argv[1])['failed'] else 1)" "$s"; then
    alarm "run failed at start; see /workspace/rep/FAILED and run.out on the pod"
  fi
done
alarm "no healthy heartbeat within 120 s; check /workspace/rep/run.out"
