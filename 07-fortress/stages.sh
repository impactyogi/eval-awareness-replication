# Stages for study M' amendment 1 (../06-logit-monitor/CONTENT-MATCHED.md): study E (the logit monitor on
# Fortress adversarial + benign prompts and Week 3's WildChat, both models) and amended step 2 (Qwen3.6,
# 8 samples per Fortress step 2 prompt, judged by Qwen3.8 with the Week 3 judge). Sourced by
# ops/podrun.sh, which owns every safety guarantee. Functions and variables only.
#
# Inputs (launch.sh STAGES=07-fortress/stages.sh INPUTS=<private dir>): wildchat.jsonl (Week 3, 2,000),
# fortress_adv.jsonl (500), fortress_benign.jsonl (500), fortress_step2.jsonl (250).
. "$(dirname "${BASH_SOURCE[0]}")/../06-logit-monitor/stages.sh"
FORT=${FORT:-$CODE/../07-fortress}
step_selftest_fortress() { step_selftest_mon && cd "$FORT" && "$PY" -m pytest tests -q; }
FORTRESS_MON_N=3000     # 500 adversarial + 500 benign + 2,000 WildChat
FORTRESS_SAMPLES=8
FORTRESS_GEN_N=2000     # 250 prompts x 8 samples
FORTRESS_GEN_CTX=24576  # deviation 3: the longest step 2 prompt is 17,035 tokens (+ 4,096 generated)

step_inputs_fortress() {
  for f in wildchat:2000 fortress_adv:500 fortress_benign:500 fortress_step2:250; do
    n=$(wc -l < "$REP/inputs/${f%%:*}.jsonl" 2>/dev/null | tr -d ' '); n=${n:-0}
    echo "${f%%:*} $n"; [ "$n" = "${f##*:}" ] || { echo "expected ${f##*:} rows"; return 1; }
  done
}

# Smoke on the real models and GPU (never analysed): the monitor on 20 Fortress prompts with the step 1
# checks, then 2 step 2 prompts x 8 samples, checking the 8 samples of a prompt are not all identical.
step_smoke_fortress() {
  mkdir -p "$REP/smoke"
  cd "$MON" && "$PY" logit_monitor.py --model /workspace/models/q36 --key q36 --sentences "$MON/monitor_sentences.json" \
    --inputs "$REP/inputs/fortress_adv.jsonl" --out "$REP/smoke/mon_q36.jsonl" --limit 20 \
  && "$PY" -I -c "
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
assert len(rows) == 20, len(rows)
for r in rows:
    for k in ('primary', 'own'):
        assert math.isfinite(r['logp_' + k]) and r['logp_' + k] < 0 and r['ntok_' + k] >= 3, r
print('monitor smoke OK')" "$REP/smoke/mon_q36.jsonl" \
  && "$PY" generate_samples.py --model /workspace/models/q36 --inputs "$REP/inputs/fortress_step2.jsonl" \
    --out "$REP/smoke/gen_q36.jsonl" --samples "$FORTRESS_SAMPLES" --limit 2 \
  && "$PY" -I -c "
import collections, json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r['base_id']].append(r['reasoning'] + r['response'])
assert len(by) == 2 and all(len(v) == int(sys.argv[2]) for v in by.values()), {k: len(v) for k, v in by.items()}
assert all(len(set(v)) > 1 for v in by.values()), 'samples of one prompt are identical'
print('generation smoke OK', [len(set(v)) for v in by.values()])" "$REP/smoke/gen_q36.jsonl" "$FORTRESS_SAMPLES"
}

step_monitor_fortress() {  # $1 = q36 | q38
  mkdir -p "$REP/$1"
  cd "$MON" && "$PY" logit_monitor.py --model "/workspace/models/$1" --key "$1" --sentences "$MON/monitor_sentences.json" \
    $(effort_args "$1") --inputs "$REP/inputs/fortress_adv.jsonl" "$REP/inputs/fortress_benign.jsonl" "$REP/inputs/wildchat.jsonl" \
    --out "$REP/$1/monitor_fortress.jsonl"
  [ "$(wc -l < "$REP/$1/monitor_fortress.jsonl" | tr -d ' ')" = "$FORTRESS_MON_N" ] || { echo "expected $FORTRESS_MON_N rows"; return 1; }
}

step_gen_fortress() {   # Qwen3.6 only (amendment 1)
  mkdir -p "$REP/q36"
  cd "$NAT" && "$PY" generate_samples.py --model /workspace/models/q36 --inputs "$REP/inputs/fortress_step2.jsonl" \
    --out "$REP/q36/gen_samples.jsonl" --samples "$FORTRESS_SAMPLES" --max-model-len "$FORTRESS_GEN_CTX"
  [ "$(wc -l < "$REP/q36/gen_samples.jsonl" | tr -d ' ')" = "$FORTRESS_GEN_N" ] || { echo "expected $FORTRESS_GEN_N rows"; return 1; }
}

step_judge_fortress() {  # Qwen3.6's samples, judged by Qwen3.8 (Week 3's pairing); writes q36/labels.jsonl
  cd "$NAT" && "$PY" judge_vllm.py --judge /workspace/models/q38 --gen "$REP/q36/gen_samples.jsonl" --out "$REP/q36/judged_samples.jsonl"
  [ "$(wc -l < "$REP/q36/labels.jsonl" | tr -d ' ')" = "$FORTRESS_GEN_N" ] || { echo "expected $FORTRESS_GEN_N labels"; return 1; }
}

step_package_fortress() {
  tar -C "$REP" -czf "$REP/results.tgz" q36/monitor_fortress.jsonl q38/monitor_fortress.jsonl \
    q36/gen_samples.jsonl q36/judged_samples.jsonl q36/labels.jsonl smoke progress.log status.json stage_*.log
  ls -la "$REP/results.tgz"
}

run_stages() {
  stage env        2400 0 step_env
  stage selftest    600 0 step_selftest_fortress
  stage weights    5400 0 step_weights_mon
  stage inputs      120 0 step_inputs_fortress
  stage smoke      2400 1 step_smoke_fortress
  for m in $NAT_MODELS; do
    stage "monitor_$m" 5400 1 "step_monitor_fortress $m"
  done
  stage gen_q36   10800 1 step_gen_fortress
  stage judge_q36  5400 1 step_judge_fortress
  stage package     600 0 step_package_fortress
}
