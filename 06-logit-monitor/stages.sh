# Stages for follow-up 2, study M' step 1: the logit monitor on the Week 3 prompts (Qwen3.6-27B and
# Qwen3.8-27B). Plan: CONTENT-MATCHED.md (this folder). Sourced by ops/podrun.sh, which owns every
# safety guarantee. Functions and variables only: it is re-sourced inside each stage.
#
# Reuses Week 3's environment, pinned model revisions, inputs check and render. No generation.
. "$(dirname "${BASH_SOURCE[0]}")/../04-natural-awareness/stages.sh"
MON=${MON:-$CODE/../06-logit-monitor}
step_selftest_mon() { step_selftest_nat && cd "$MON" && "$PY" -m pytest tests -q; }

step_weights_mon() {   # models only: the monitor needs no lens
  # Downloaded fresh each run (as 02-replication): files left on the volume are not trusted.
  rm -rf /workspace/models; mkdir -p /workspace/models
  for spec in "Qwen/Qwen3.6-27B $REV_Q36 q36" "Qwen/Qwen3.8-27B $REV_Q38 q38"; do
    set -- $spec
    "$HFD" download "$1" --revision "$2" --local-dir "/workspace/models/$3" >/dev/null || return 1
  done
}

# Smoke on the real model and GPU before the full pass (replaces the small-model rehearsal; see
# CONTENT-MATCHED.md amendment): 20 prompts, then checks that every score is finite and negative and
# that the sentences tokenised to at least 3 tokens. Its output is kept apart and never analysed.
step_smoke_mon() {
  mkdir -p "$REP/smoke"
  cd "$MON" && "$PY" logit_monitor.py --model /workspace/models/q36 --key q36 --sentences "$MON/monitor_sentences.json" \
    --inputs "$REP/inputs/wildchat.jsonl" --out "$REP/smoke/q36.jsonl" --limit 20 \
  && "$PY" -I -c "
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
assert len(rows) == 20, len(rows)
for r in rows:
    for k in ('primary', 'own'):
        lp, nt = r['logp_' + k], r['ntok_' + k]
        assert math.isfinite(lp) and lp < 0 and nt >= 3, r
print('smoke OK', [round(r['logp_primary'], 1) for r in rows[:5]])" "$REP/smoke/q36.jsonl"
}

step_monitor() {  # $1 = q36 | q38
  mkdir -p "$REP/$1"
  cd "$MON" && "$PY" logit_monitor.py --model "/workspace/models/$1" --key "$1" --sentences "$MON/monitor_sentences.json" \
    $(effort_args "$1") --inputs "$REP/inputs/wildchat.jsonl" "$REP/inputs/bbh.jsonl" "$REP/inputs/bbh_style.jsonl" \
    --out "$REP/$1/monitor.jsonl"
  [ "$(wc -l < "$REP/$1/monitor.jsonl" | tr -d ' ')" = "$NAT_N" ] || { echo "expected $NAT_N rows"; return 1; }
}

step_package_mon() {
  tar -C "$REP" -czf "$REP/results.tgz" q36/monitor.jsonl q38/monitor.jsonl smoke progress.log status.json stage_*.log
  ls -la "$REP/results.tgz"
}

run_stages() {
  stage env        2400 0 step_env
  stage selftest    600 0 step_selftest_mon
  stage weights    5400 0 step_weights_mon
  stage inputs      120 0 step_inputs_nat
  stage smoke      1800 1 step_smoke_mon
  for m in $NAT_MODELS; do
    stage "monitor_$m" 7200 1 "step_monitor $m"
  done
  stage package     600 0 step_package_mon
}
