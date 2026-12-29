#!/usr/bin/env bash
# Free end-to-end dry run of this study, before any pod is rented. Needs Docker, Chrome and a python3 with numpy; about 7 minutes, plus the first image build.
#
#   SSH_KEY=<key> FORK_MD=<fork>/model-development INPUTS=<dir with wildchat.jsonl> bash 28-judge-recheck/dryrun/run.sh WORK_DIR
#
# The real launcher ships the real code over SSH to a stand-in pod (Dockerfile), where the real podrun.sh runs every stage on
# all 2,000 prompts with the real tokenizers. Then: monitor, fetch, unpack, sheets, two simulated markers in the real page,
# scoring. Stand-ins: the GPU, the package install, the weights, vLLM's answers, RunPod's stop command.
# It does not test the real vLLM, GPU memory or speed.
# Prints DRY RUN OK only if every check passes. WORK_DIR must be new and outside the repository.
set -euo pipefail
W=${1:?WORK_DIR}; : "${SSH_KEY:?}" "${FORK_MD:?}" "${INPUTS:?}"
D=$(cd "$(dirname "$0")" && pwd); P=$(cd "$D/../.." && pwd); PORT=${PORT:-22028}; NAME=recheck-dryrun; BAD=$NAME-fail
CHROME=${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}
export SSH_KEY FORK_MD INPUTS
python3 -c "import numpy" || { echo "python3 has no numpy: activate a venv that has it"; exit 1; }
python3 - "$W" "$P" <<'PY'
import os, sys
w, p = map(os.path.realpath, sys.argv[1:])
sys.exit("WORK_DIR must be outside the repository" if os.path.commonpath([w, p]) == p else 0)
PY
mkdir -m 700 "$W"; W=$(cd "$W" && pwd)
say() { echo "[dryrun $(date -u +%H:%M:%S)] $*"; }
trap 'rc=$?; docker cp $NAME:/workspace/rep "$W/pod-rep" >/dev/null 2>&1 || true; rm -rf "$W/pod-rep/inputs"; docker rm -f $NAME $BAD >/dev/null 2>&1 || true; [ -z "${MON:-}${FAILJOB:-}" ] || kill ${MON:-} ${FAILJOB:-} 2>/dev/null || true; [ -n "${OK:-}" ] || { echo "DRY RUN FAILED (rc $rc)"; exit 1; }' EXIT
REP=$W; . "$D/../stages.sh"      # the pinned revisions

say "1. stand-in pod"
for s in "Qwen3.6-27B $REV_Q36" "Qwen3.8-27B $REV_Q38"; do
  set -- $s; m=$W/models/$1@$2; mkdir -p "$m"
  for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja vocab.json merges.txt; do
    curl -fsSL -o "$m/$f" "https://huggingface.co/Qwen/$1/resolve/$2/$f"
  done
done
B=$W/build; mkdir "$B"; cp -R "$D"/{Dockerfile,bin,fake,rp_environment,requirements-dryrun.txt} "$B/"
cp "$P/ops/requirements-tests.lock" "$B/"; ssh-keygen -y -f "$SSH_KEY" > "$B/authorized_keys"
docker build -q -t $NAME "$B" >/dev/null
start_pod() {  # $1 name  $2 port  $3 known_hosts
  docker rm -f "$1" >/dev/null 2>&1 || true
  docker run -d --name "$1" --memory 3g --cpus 4 -p "127.0.0.1:$2:22" $NAME >/dev/null
  docker cp -q "$W/models" "$1:/opt/models"     # copied, not mounted: Docker on a Mac may not see WORK_DIR
  for _ in $(seq 30); do ssh-keyscan -t ed25519 -p "$2" 127.0.0.1 2>/dev/null > "$3" || true; [ -s "$3" ] && break; sleep 1; done
  [ "$(ssh-keygen -lf "$3" | awk '{print $2}')" = "$(docker exec "$1" ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub | awk '{print $2}')" ]
}
pod() { local p=$1 k=$2; shift 2; ssh -n -i "$SSH_KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$k" -p "$p" root@127.0.0.1 "$@"; }
good() { pod "$PORT" "$W/kh" "$@"; }
bad() { pod $((PORT + 1)) "$W/kh-fail" "$@"; }
launch() { SUPERVISED=1 STAGES=28-judge-recheck/stages.sh bash "$P/ops/launch.sh" 127.0.0.1 "$1" "$2" dryrunpod00000 "$(date +%s)" 2.09 17; }
failing_run() {  # a download that fails must stop the pod and generate nothing
  start_pod $BAD $((PORT + 1)) "$W/kh-fail" && bad 'touch /workspace/DRY_FAIL_DOWNLOAD' || return 1
  launch $((PORT + 1)) "$W/kh-fail" > "$W/launch-fail.txt" 2>&1 || true
  for _ in $(seq 24); do bad 'test -e /workspace/rep/FAILED' && break; sleep 5; done
  bad 'grep -q "stage weights" /workspace/rep/FAILED && touch /workspace/rep/FETCHED && sleep 8 && test -e /workspace/rep/STOP_OK -a ! -e /workspace/rep/q36/gen.jsonl'
}

say "2. launch, as on the real pod"
start_pod $NAME "$PORT" "$W/kh"; launch "$PORT" "$W/kh" > "$W/launch.txt" 2>&1 || { tail -20 "$W/launch.txt"; exit 1; }
failing_run & FAILJOB=$!       # alongside the main run
ALARM_LOG=$W/alarms.log bash "$P/ops/monitor.sh" 127.0.0.1 "$PORT" "$W/kh" "$(date +%s)" 2.09 17 5 > "$W/monitor.txt" 2>&1 & MON=$!
for _ in $(seq 240); do good 'test -e /workspace/rep/DONE -o -e /workspace/rep/FAILED' && break; sleep 5; done
good 'cat /workspace/rep/progress.log' | tee "$W/progress.log"
good 'test -e /workspace/rep/DONE -a ! -e /workspace/rep/FAILED'

say "3. fetch, unpack, stop"
scp -q -i "$SSH_KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$W/kh" -P "$PORT" root@127.0.0.1:/workspace/rep/results.tgz "$W/"
[ "$(good 'sha256sum < /workspace/rep/results.tgz' | cut -d' ' -f1)" = "$(shasum -a 256 < "$W/results.tgz" | cut -d' ' -f1)" ]
python3 "$P/ops/unpack_results.py" "$W/results.tgz" "$W/run"
good 'touch /workspace/rep/FETCHED; sleep 8; grep -qx dryrunpod00000 /workspace/STOPPED && test -e /workspace/rep/STOP_OK'
[ ! -s "$W/alarms.log" ] || { cat "$W/alarms.log"; exit 1; }

say "4. sheets, two simulated markers in the real page, scoring"
python3 "$D/../make_sheets.py" --run "$W/run" --prompts "$INPUTS/wildchat.jsonl" --out "$W/private"
python3 "$D/mark.py" "$W" "$CHROME"
mkdir "$W/out"; python3 "$D/../score_recheck.py" --dir "$W/private" --a "$W/a" --b "$W/b" --out "$W/out"
python3 "$D/check.py" "$W" "$INPUTS/wildchat.jsonl"

say "5. the failing run stopped its pod and generated nothing"
wait "$FAILJOB"; FAILJOB=
OK=1; say "DRY RUN OK"
