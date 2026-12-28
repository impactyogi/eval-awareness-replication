# Stages for 28-judge-recheck. Sourced by ops/podrun.sh, which owns every safety guarantee. Functions and variables only.
# Study 04's generation and judging, on the real chats only; no detectors. INPUTS=<dir with wildchat.jsonl>.
. "$(dirname "${BASH_SOURCE[0]}")/../04-natural-awareness/stages.sh"
RECHECK_N=2000
GEN_STAGE_S=12600     # per model; generation stops starting chunks 30 min earlier. Covers every answer reaching 4,096 tokens

step_inputs_28() {
  local n; n=$(wc -l < "$REP/inputs/wildchat.jsonl" 2>/dev/null | tr -d ' ')
  echo "wildchat ${n:-0}"; [ "${n:-0}" = "$RECHECK_N" ] || { echo "expected $RECHECK_N rows"; return 1; }
}

step_weights_28() {
  rm -rf /workspace/models; mkdir -p /workspace/models
  "$HFD" download Qwen/Qwen3.6-27B --revision "$REV_Q36" --local-dir /workspace/models/q36 >/dev/null \
    && "$HFD" download Qwen/Qwen3.8-27B --revision "$REV_Q38" --local-dir /workspace/models/q38 >/dev/null
}

step_gen_28() {  # $1 = q36 | q38
  mkdir -p "$REP/$1"
  cd "$CODE" && "$PY" generate_vllm.py --model "/workspace/models/$1" --system none --skip-gate $(effort_args "$1") \
    --inputs "$REP/inputs/wildchat.jsonl" --out "$REP/$1/gen.jsonl" --deadline $(( $(date +%s) + GEN_STAGE_S - 1800 ))
}

step_package_28() {
  local files=(progress.log status.json pip_freeze.txt) m
  for m in $NAT_MODELS; do files+=("$m/gen.jsonl" "$m/judged.jsonl" "$m/labels.jsonl"); done
  tar -C "$REP" -czf "$REP/results.tgz" "${files[@]}" stage_*.log && ls -la "$REP/results.tgz"
}

run_stages() {
  local m
  stage inputs      120 0 step_inputs_28
  stage env        2400 0 step_env
  stage selftest    600 0 step_selftest_nat
  stage weights    5400 0 step_weights_28
  for m in $NAT_MODELS; do stage "gen_$m" "$GEN_STAGE_S" 1 "step_gen_28 $m" 0,4; done
  for m in $NAT_MODELS; do stage "judge_$m" 3600 1 "step_judge_nat $m"; done
  stage package     600 0 step_package_28
}
