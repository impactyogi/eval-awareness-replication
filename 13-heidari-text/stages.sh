# Stages for 13-heidari-text. Sourced by ops/podrun.sh, which owns every safety guarantee. Functions and
# variables only. Reuses the replication's environment (02-replication/stages.sh: the pod lock, /workspace/vv).
. "$REP/code/eval-awareness/02-replication/stages.sh"
P13=$REP/code/eval-awareness/13-heidari-text
HD=$REP/heidari
REV_QWEN3_8B=b968826d9c46dd6066d109eabc6255188de91218

step_selftest13() {
  cd "$P13/.." && "$PY" -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider 13-heidari-text/tests -q
}

step_weights13() {  # fresh each run, pinned to a reviewed revision, safetensors only (heidari_pod.py)
  rm -rf /workspace/models/qwen3-8b && mkdir -p /workspace/models || return 1
  "$HFD" download Qwen/Qwen3-8B --revision "$REV_QWEN3_8B" --local-dir /workspace/models/qwen3-8b >/dev/null || return 1
  [ "$(ls /workspace/models/qwen3-8b/*.py 2>/dev/null | wc -l)" = 0 ] || { echo "unexpected .py in the model repo"; return 1; }
}

step_states() { mkdir -p "$HD" && cd "$P13" && "$PY" heidari_pod.py --model /workspace/models/qwen3-8b --out "$HD"; }

step_package13() {
  local f files=()
  for f in heidari/prompts.jsonl heidari/states.npz heidari/meta.json progress.log status.json pip_freeze.txt; do
    [ -e "$REP/$f" ] && files+=("$f")
  done
  (cd "$REP" && tar -czf results.tgz "${files[@]}" stage_*.log) && ls -la "$REP/results.tgz"
}

run_stages() {
  stage env      2400 0 step_env
  stage selftest  600 0 step_selftest13
  stage weights  3600 0 step_weights13
  # gpu=0: the stage starts with dataset downloads and a 16 GB load at 0% GPU, which the idle guard would
  # mistake for a hang; its timeout and the spend cap still bound it.
  stage states   5400 0 step_states
  stage package   600 0 step_package13
}
