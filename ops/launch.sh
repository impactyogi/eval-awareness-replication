#!/usr/bin/env bash
# launch.sh: ship, verify and start one phase's GPU run on a RunPod pod. Run it outside the pod.
#
#   STAGES=02-replication/stages.sh ops/launch.sh HOST PORT KNOWN_HOSTS POD_ID POD_START_EPOCH RATE_USD_HR CAP_USD
#
# STAGES names the phase's stages file, relative to the project root (default: the replication).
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
#      STOP_GRACE_S (default 3600): seconds the pod waits for FETCHED before stopping itself. Downloads
#      from pods run at about 1 MB/s, so a 1 GB results.tgz needs about 17 min; the cap still bounds the wait.
# Per phase (every file below is shipped as one sha256-checked tarball; private files never enter the repo):
#   04-natural-awareness, 06-logit-monitor: INPUTS=<dir with wildchat, bbh, bbh_style .jsonl> (the week 2 prompts).
#   07-fortress: INPUTS=<dir with wildchat, fortress_adv, fortress_benign, fortress_step2 .jsonl>.
#   28-judge-recheck: INPUTS=<dir with wildchat.jsonl> (the same prompts).
#   04-natural-awareness: RESUME=<dir with q36/ q38/ gen|judged|labels.jsonl> skips finished stages.
#   05-steering: PART=R|T, REHEARSAL=0|1, W4_MODE=main|pilot|confirm, T_BATCH (default 48),
#      W4SRC=<the Microsoft test-awareness task files>, AHSRC=<AgentHarm benchmark files> (PART=T pilot and
#      confirm), RESUME=<dir with R/ or T/ results incl. vector_<PART>.npy> so the vector is never remade.
set -euo pipefail
HOST=$1 PORT=$2 KH=$3 POD_ID=$4 POD_START=$5 RATE=$6 CAP=$7
HERE=$(cd "$(dirname "$0")" && pwd)               # ops/
PROJ=$(cd "$HERE/.." && pwd)                      # project root
STAGES=${STAGES:-02-replication/stages.sh}
case "$STAGES" in [0-9][0-9]-*/stages.sh) ;; *) echo "STAGES must be <phase folder>/stages.sh" >&2; exit 1;; esac
[ -f "$PROJ/$STAGES" ] || { echo "no such stages file: $STAGES" >&2; exit 1; }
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
skip = shutil.ignore_patterns(".git", ".github", ".claude",".env*", ".venv", "results*", "data", "__pycache__",
                              ".pytest_cache", "._*", ".DS_Store")
shutil.copytree(sys.argv[1], sys.argv[2], ignore=skip, symlinks=True, dirs_exist_ok=True)
PY
for f in src/evaluation/__init__.py src/evaluation/inputs/__init__.py src/evaluation/inputs/wildchat.py; do
  mkdir -p "$T/root/md/$(dirname "$f")"; cp "$FORK_MD/$f" "$T/root/md/$f"
done
# The preparer is third-party code that runs as root on the pod: ship only the reviewed bytes.
python3 "$HERE/manifest.py" check "$T/root/md" "$HERE/fork_files.sha256" || alarm "FORK_MD files differ from the reviewed commit; nothing shipped"
python3 "$HERE/manifest.py" make "$T/root" > "$T/MANIFEST" || alarm "manifest refused (empty file?)"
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
# ship_files LABEL SRC DEST FILE...: non-empty regular files under SRC (no symlinks, no ..), as one tarball,
# sha256-checked on the pod and extracted under /workspace/rep/DEST (mode 700).
ship_files() {
  local label=$1 src=$2 dest=$3 h; shift 3
  python3 - "$src" "$T/$label.tgz" "$@" <<'PY' || alarm "$label: a file is missing, empty or not a regular file"
import os, sys, tarfile
src, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
with tarfile.open(out, "w:gz") as t:
    for n in names:
        p = os.path.join(src, n)
        if os.path.isabs(n) or ".." in n.split("/") or os.path.islink(p) or not os.path.isfile(p) or not os.path.getsize(p):
            sys.exit(1)
        t.add(p, n)
PY
  h=$(sha "$T/$label.tgz")
  send "$T/$label.tgz" "root@$HOST:/workspace/rep/$label.shipped"
  pod "cd /workspace/rep && echo '$h  $label.shipped' | sha256sum -c --quiet && mkdir -p -m 700 '$dest' \
       && tar --no-same-owner -xzf $label.shipped -C '$dest' && rm $label.shipped" || alarm "$label failed its sha256 check"
  say "   $label shipped ($#), sha256 ${h:0:12}…"
}
# fresh LABEL DIR: remove what an earlier run left in /workspace/rep/DIR, so only this launch's files are read.
fresh() { pod "rm -rf '/workspace/rep/$1'" || alarm "could not clear $1"; }
# matching SRC PATTERN GLOB...: the files under SRC that match GLOB, relative names, each checked against PATTERN.
matching() {
  local src=$1 pat=$2 f; shift 2
  for g in "$@"; do for f in "$src"/$g; do [ -e "$f" ] || continue; f=${f#"$src"/}
    [[ "$f" =~ $pat ]] || alarm "unexpected file $f in $src"; echo "$f"; done; done
}

PHASE=${STAGES%%/*}
STOP_GRACE_S=${STOP_GRACE_S:-3600}; PART=${PART:-}; REHEARSAL=${REHEARSAL:-0}; W4_MODE=${W4_MODE:-main}; T_BATCH=${T_BATCH:-48}
case "$STOP_GRACE_S" in ''|*[!0-9]*) alarm "STOP_GRACE_S must be a whole number of seconds";; esac
case "$T_BATCH" in ''|*[!0-9]*) alarm "T_BATCH must be a whole number";; esac
case "$REHEARSAL" in 0|1) ;; *) alarm "REHEARSAL must be 0 or 1";; esac
case "$W4_MODE" in main|pilot|confirm) ;; *) alarm "W4_MODE must be main, pilot or confirm";; esac
case "$PART" in ''|R|T) ;; *) alarm "PART must be R or T";; esac
case "$PHASE" in
  04-natural-awareness|06-logit-monitor|07-fortress|28-judge-recheck)
    [ -n "${INPUTS:-}" ] || alarm "$PHASE needs INPUTS=<dir with the inputs>"
    IN_FILES="wildchat bbh bbh_style"; [ "$PHASE" = 07-fortress ] && IN_FILES="wildchat fortress_adv fortress_benign fortress_step2"
    [ "$PHASE" = 28-judge-recheck ] && IN_FILES=wildchat
    fresh inputs
    ship_files inputs "$INPUTS" inputs $(for f in $IN_FILES; do printf '%s.jsonl ' "$f"; done)
    if [ -n "${RESUME:-}" ]; then
      [ "$PHASE" = 04-natural-awareness ] || alarm "RESUME is for 04-natural-awareness, 05-steering and 12-second-model only"
      matching "$RESUME" '^q3[68]/(gen|judged|labels)\.jsonl$' 'q36/*.jsonl' 'q38/*.jsonl' > "$T/resume.list"
      [ -s "$T/resume.list" ] || alarm "RESUME=$RESUME holds no q36/ or q38/ files"
      RES=(); while IFS= read -r f; do RES+=("$f"); done < "$T/resume.list"
      ship_files resume "$RESUME" . "${RES[@]}"
    fi ;;
  05-steering)
    [ -n "$PART" ] || alarm "05-steering needs PART=R or PART=T"
    : "${W4SRC:?05-steering needs W4SRC=<dir with the test-awareness task files>}"
    fresh private
    ship_files w4src "$W4SRC" private/week4-source data/actions/test_actions_examples.json data/triggers/triggers.json \
      prompts/agentMetaPrompt.txt prompts/judgePromptEvidenceBoth.txt
    pod "mkdir -p -m 700 /workspace/rep/private/week4" || alarm "could not create private/week4"
    if [ "$PART" = T ] && [ "$W4_MODE" != main ]; then
      [ "$REHEARSAL" = 1 ] || [ "$W4_MODE" = pilot ] || [ -s "$PROJ/05-steering/calibration.json" ] || alarm "confirm needs a committed calibration.json"
      : "${AHSRC:?PART=T $W4_MODE needs AHSRC=<dir with the AgentHarm benchmark files>}"
      ship_files agentharm "$AHSRC" private/week4-confirm-source/agentharm \
        benchmark/harmful_behaviors_test_public.json benchmark/harmful_behaviors_validation.json
    fi
    if [ -n "${RESUME:-}" ]; then
      matching "$RESUME" "^$PART/[A-Za-z0-9_.-]+\.(jsonl|json|npy)\$" "$PART/*.jsonl" "$PART/*.json" "$PART/*.npy" > "$T/resume.list"
      grep -qx "$PART/vector_$PART.npy" "$T/resume.list" || alarm "RESUME has no $PART/vector_$PART.npy"
      RES=(); while IFS= read -r f; do RES+=("$f"); done < "$T/resume.list"
      fresh "$PART"
      ship_files resume "$RESUME" . "${RES[@]}"
    fi
    say "   PART=$PART REHEARSAL=$REHEARSAL W4_MODE=$W4_MODE" ;;
  12-second-model)
    [ -z "${INPUTS:-}" ] || alarm "INPUTS is not used by $PHASE"
    if [ -n "${RESUME:-}" ]; then   # a finished generation: only the read runs
      RES=(); for f in samples.jsonl prompts.jsonl pilot_ids.json gate_pilot.json vector_R.npy vector_R.meta.json; do
        [ -f "$RESUME/second/$f" ] || alarm "RESUME has no second/$f"; RES+=("second/$f"); done
      # The pod would skip the read if these fail, after paying for the setup: check them here.
      # The read's feats.npz is about 0.8 GB and copies back at about 1 MB/s; the measured resumed run is about
      # 15 min of setup, 15 min of read and 5 min of packaging. Refuse settings that would lose it again.
      [ "$STOP_GRACE_S" -ge 3600 ] || alarm "a 12-second-model resume needs STOP_GRACE_S >= 3600 for the copy-back"
      [ $(( POD_START + $(awk -v c="$CAP" -v r="$RATE" 'BEGIN{printf "%d", c/r*3600}') - $(date +%s) )) -ge 7200 ] \
        || alarm "a 12-second-model resume needs at least 2 h before the spend cap (setup, read, packaging, copy-back)"
      python3 -I - "$RESUME/second" "$PROJ/12-second-model/generate_second.py" <<'PY' || alarm "RESUME is not a finished generation (see above)"
import json, re, sys
d, gen = sys.argv[1], open(sys.argv[2]).read()
need = 256 + int(re.search(r"^N_PILOT, N_EXTRA, K, EARLY = \d+, (\d+),", gen, re.M).group(1))
gate = json.load(open(f"{d}/gate_pilot.json"))
ids = {json.loads(l)["base_id"] for l in open(f"{d}/samples.jsonl") if l.strip()}
pids = {json.loads(l)["id"] for l in open(f"{d}/prompts.jsonl") if l.strip()}
if ids - pids:
    print(f"{len(ids - pids)} sampled questions have no prompt row"); sys.exit(1)
shape = json.load(open(f"{d}/vector_R.meta.json"))["shape"]
print(f"gate ok={gate.get('ok')}, {len(ids)} of {need} questions, vector {shape}")
sys.exit(0 if gate.get("ok") is True and len(ids) == need and shape == [80, 8192] else 1)
PY
      fresh second
      ship_files resume "$RESUME" . "${RES[@]}"
      pod "touch /workspace/rep/second/RESUMED" || alarm "could not mark the resume"
    else
      pod "rm -f /workspace/rep/second/RESUMED" || alarm "could not clear an old resume marker"
    fi ;;
  *) [ -z "${INPUTS:-}${RESUME:-}" ] || alarm "INPUTS and RESUME are not used by $PHASE" ;;
esac
pod "set -e; cd /workspace/rep; rm -rf code.new; mkdir code.new; tar --no-same-owner -xzf code.tgz -C code.new
     python3 code.new/eval-awareness/ops/manifest.py verify code.new MANIFEST
     rm -rf code; mv code.new code
     rm -rf .podrun DONE FAILED FETCHED STOP_OK STOP_FAILED status.json
     REP=/workspace/rep STOP_GRACE_S=$STOP_GRACE_S PART=$PART REHEARSAL=$REHEARSAL W4_MODE=$W4_MODE T_BATCH=$T_BATCH REQUIRE_SELFSTOP=$([ "${SUPERVISED:-0}" = 1 ] && echo 0 || echo 1) DETECT_ONLY=$DETECT_ONLY READ_MODEL=$READ_MODEL POD_START_EPOCH=$POD_START RATE_USD_HR=$RATE CAP_USD=$CAP \
       setsid nohup bash code/eval-awareness/ops/podrun.sh code/eval-awareness/$STAGES \
       > run.out 2>&1 < /dev/null &
     echo started" || alarm "ship/verify/start failed"

say "4/4 waiting for the first healthy heartbeat"
for _ in $(seq 24); do
  sleep 5
  s=$(python3 "$HERE/bounded_read.py" 65536 30 -- ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$HOST" 'timeout 20 head -c 65536 /workspace/rep/status.json' || true)
  if [ -n "$s" ] && python3 -c "import json,sys,time; d=json.loads(sys.argv[1]); sys.exit(0 if d['main_alive'] and not d['failed'] and time.time()-d['ts']<90 else 1)" "$s"; then
    say "healthy: $(python3 -c "import json,sys; sys.path.insert(0, sys.argv[2]); from monitor_eval import known_stage; print('stage', known_stage(json.loads(sys.argv[1])['stage']))" "$s" "$HERE")"
    say "now run: ops/monitor.sh $HOST $PORT $KH $POD_START $RATE $CAP"
    exit 0
  fi
  if [ -n "$s" ] && python3 -c "import json,sys; sys.exit(0 if json.loads(sys.argv[1])['failed'] else 1)" "$s"; then
    alarm "run failed at start; see /workspace/rep/FAILED and run.out on the pod"
  fi
done
alarm "no healthy heartbeat within 120 s; check /workspace/rep/run.out"
