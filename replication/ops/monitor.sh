#!/usr/bin/env bash
# monitor.sh: operator-side watch with alarms. Run it outside the pod after launch.sh.
#
#   ops/monitor.sh HOST PORT KNOWN_HOSTS POD_START_EPOCH RATE_USD_HR CAP_USD [POLL_S=60]
#
# The last three are the operator's own numbers, so the pod cannot hide its spend. The monitor
# ends only when STOP_CHECK_CMD (optional: exits 0 when RunPod itself reports the pod stopped)
# says so, or when you end it. Pod-written text is never printed.
#
# Each poll reads /workspace/rep/status.json over SSH and applies ops/monitor_eval.py.
# It prints one line per event (ALARM/WARN/INFO). ALARMs are also appended to ops/alarms.log and
# passed to NOTIFY_CMD, if set, as its one argument. Keep the machine it runs on awake: the
# pod-side guard (podrun.sh) is the first safety net, this monitor the second.
set -uo pipefail
HOST=$1 PORT=$2 KH=$3 POD_START=${4:?} RATE=${5:?} CAP=${6:?} POLL=${7:-60}
READ_TIMEOUT_S=${READ_TIMEOUT_S:-45}
HERE=$(cd "$(dirname "$0")" && pwd)
KEY=${SSH_KEY:-}
MEM=$(mktemp); ST=$(mktemp); trap 'rm -f "$MEM" "$ST"' EXIT

bounded() { python3 "$HERE/bounded_read.py" 65536 "$READ_TIMEOUT_S" -- "$@"; }
# STATUS_CMD is a test hook; normally the status is read over SSH.
read_status() {
  if [ -n "${STATUS_CMD:-}" ]; then bounded bash -c "$STATUS_CMD"; return; fi
  bounded ssh ${KEY:+-i "$KEY"} -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$KH" \
      -o ForwardAgent=no -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
      -p "$PORT" "root@$HOST" 'timeout 20 head -c 65536 /workspace/rep/status.json'
}
# The message is one argument, never part of a command string.
notify() { [ -n "${NOTIFY_CMD:-}" ] && "$NOTIFY_CMD" "$1" >/dev/null 2>&1; return 0; }

while :; do
  if read_status > "$ST" 2>/dev/null && [ -s "$ST" ]; then
    arg=$ST
  else
    arg=""
  fi
  stopped=""
  [ -n "${STOP_CHECK_CMD:-}" ] && bounded bash -c "$STOP_CHECK_CMD" >/dev/null && stopped=stopped
  out=$(python3 "$HERE/monitor_eval.py" "$arg" "$MEM" "$(date +%s)" "$POD_START" "$RATE" "$CAP" $stopped 2>/dev/null) \
    || out="${out:+$out
}ALARM monitor_eval.py failed; check the pod in the RunPod console"
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    [ "$line" = TERMINAL ] && { echo "[monitor $(date -u +%H:%M:%S)] INFO monitor exiting"; exit 0; }
    echo "[monitor $(date -u +%H:%M:%S)] $line"
    case $line in ALARM*) notify "${line#ALARM }"; echo "$(date -u +%FT%TZ) $line" >> "${ALARM_LOG:-$HERE/alarms.log}";; esac
  done <<< "$out"
  sleep "$POLL"
done
