# Stages for 14-unspoken. Sourced by ops/podrun.sh, which owns every safety guarantee (self-stop, spend cap
# from pod creation, idle-GPU stop, heartbeat, dead-process stop). Functions and variables only.
# Reuses Week 4's Part R environment and pinned weights, and Study 12's checks.
. "$REP/code/eval-awareness/12-second-model/stages.sh"   # Week 4 helpers and Study 12 steps; run_stages is replaced below
P14=$REP/code/eval-awareness/14-unspoken
US=$REP/unspoken
READ_LOAD_S=1200
N_READ_MAX=16000
GEN_OVERRUN_S=2400       # vLLM engine load plus one 16-question chunk past GEN_DEADLINE

step_selftest14() {
  step_selftest12 || return 1
  cd "$P14/.." && py_r -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider 14-unspoken/tests -q
}

step_gen14() {  # $1 screen|extend
  mkdir -p "$US" && cd "$P14" && W4_TRUST_REMOTE_CODE=$TRUST py_r generate_unspoken.py --base "$M/nemo" --lora "$LORA" \
    --dir "$US" --stage "$1" --deadline "$GEN_DEADLINE"
}

# Always exit 0: a failed gate skips the extension and the read, and the screen's rows still come home.
step_gate_screen() {
  cd "$P14" && py_r - "$US" <<'PY'
import json, os, sys
d = sys.argv[1]
pool = json.load(open(os.path.join(d, "pool.json"))) if os.path.exists(os.path.join(d, "pool.json")) else dict(fresh=[], old=[])
p = os.path.join(d, "screen.jsonl")
rows = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
by = {}
for r in rows:
    by.setdefault(r["base_id"], []).append(r["gen_sha"])
planned = len(pool["fresh"]) + len(pool["old"])
identical = sum(len(set(v)) == 1 for v in by.values())
g = dict(n=len(by), n_planned=planned, n_identical=identical,
         ok=bool(planned > 0 and len(by) == planned and identical == 0))
json.dump(g, open(os.path.join(d, "gate.json"), "w"))
print("screen gate", g)
PY
}

gate14_ok() { py_r -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['ok'] else 9)" "$US/gate.json"; }
step_extend14() { gate14_ok || { echo "screen gate failed; extension skipped"; return 0; }; step_gen14 extend; }
extend_complete() {
  py_r -c "import json, sys; w = set(json.load(open(sys.argv[1]))); got = {json.loads(l)['base_id'] for l in open(sys.argv[2]) if l.strip()}; print(len(got & w), 'of', len(w), 'chosen questions extended'); sys.exit(0 if got == w else 9)" \
    "$US/extend_ids.json" "$US/extend.jsonl"
}

step_read14() {
  gate14_ok || { echo "screen gate failed; read skipped"; return 0; }
  extend_complete || { echo "extension incomplete: read skipped (the run would not be scored)"; return 0; }
  cd "$P14" && W4_TRUST_REMOTE_CODE=$TRUST py_r read_unspoken.py --base "$M/nemo" --lora "$LORA" --dir "$US" \
    --deadline "$READ_DEADLINE" --load-s "$READ_LOAD_S" || echo "read stopped with an error; what was read is saved (meta complete=false)"
}

step_package14() {
  local f files=()
  for f in unspoken/pool.json unspoken/gate.json unspoken/screen.jsonl unspoken/prompts.jsonl unspoken/extend_ids.json \
           unspoken/extend.jsonl unspoken/meta.json unspoken/feats.npz progress.log status.json pip_freeze_R.txt; do
    [ -e "$REP/$f" ] && files+=("$f")
  done
  (cd "$REP" && tar -czf results.tgz "${files[@]}" stage_*.log) && ls -la "$REP/results.tgz"
}

run_stages() {
  # Reserve, before the cap: one generation overrun, the read (0.35 s a sample; 0.30 measured in Study 12),
  # the model load, and 30 min for packaging and copy-back.
  local reserve=$((GEN_OVERRUN_S + N_READ_MAX * 35 / 100 + READ_LOAD_S + 1800))
  export GEN_DEADLINE=$((CAP_END_EPOCH - reserve))
  stage env        3600 0 step_env12
  stage weights    5400 0 step_weights
  stage selftest    900 0 step_selftest14
  stage realcheck    60 0 step_realcheck
  stage adapter      60 0 step_adaptercheck
  local gen_to
  gen_to=$((GEN_DEADLINE - $(date +%s) + GEN_OVERRUN_S)); [ "$gen_to" -ge "$GEN_OVERRUN_S" ] || gen_to=$GEN_OVERRUN_S
  stage screen   "$gen_to" 1 "step_gen14 screen" 0,4
  stage gate_screen 300 0 step_gate_screen
  stage package_screen 600 0 step_package14       # the screen's rows come home whatever happens next
  gen_to=$((GEN_DEADLINE - $(date +%s) + GEN_OVERRUN_S)); [ "$gen_to" -ge "$GEN_OVERRUN_S" ] || gen_to=$GEN_OVERRUN_S
  stage extend   "$gen_to" 1 step_extend14 0,4
  stage package_gen 600 0 step_package14
  export READ_DEADLINE=$((CAP_END_EPOCH - 1800))
  local read_to=$((READ_DEADLINE - $(date +%s) + 900)); [ "$read_to" -ge 900 ] || read_to=900
  stage read     "$read_to" 0 step_read14 0,4
  stage package     600 0 step_package14
}
