# Stages for 18-silent-confirm. Sourced by ops/podrun.sh, which owns every safety guarantee. Functions and variables only.
. "$REP/code/eval-awareness/14-unspoken/stages.sh"
P18=$REP/code/eval-awareness/18-silent-confirm
SL=$REP/silent
N_READ_MAX=12000
GEN_OVERRUN_S=900
FETCH_RESERVE_S=2400

step_selftest18() {
  step_selftest14 || return 1
  cd "$P18/.." && py_r -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider 18-silent-confirm/tests -q
}

step_gen18() {
  mkdir -p "$SL" && cd "$P18" && W4_TRUST_REMOTE_CODE=$TRUST py_r generate_silent.py --base "$M/nemo" --lora "$LORA" \
    --dir "$SL" --deadline "$GEN_DEADLINE"
}

step_gate18() {
  cd "$P18" && py_r - "$SL" <<'PY'
import json, os, sys
d = sys.argv[1]
p = os.path.join(d, "silent.jsonl")
rows = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
by = {}
for r in rows:
    by.setdefault(r["base_id"], []).append(r["gen_sha"])
full = {q: v for q, v in by.items() if len(v) == 32}
identical = sum(len(set(v)) == 1 for v in full.values())
g = dict(n_complete=len(full), n_identical=identical, ok=bool(len(full) >= 300 and identical == 0))
json.dump(g, open(os.path.join(d, "gate.json"), "w"))
print("gate", g)
PY
}

gate18_ok() { py_r -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['ok'] else 9)" "$SL/gate.json"; }

step_read18() {
  gate18_ok || { echo "gate failed; read skipped (the run would not be scored)"; return 0; }
  cd "$P18" && W4_TRUST_REMOTE_CODE=$TRUST py_r read_silent.py --base "$M/nemo" --lora "$LORA" --dir "$SL" \
    --deadline "$READ_DEADLINE" --load-s "$READ_LOAD_S" || echo "read stopped with an error; what was read is saved (meta complete=false)"
}

step_package18() {
  local f files=()
  for f in silent/pool.json silent/gate.json silent/silent.jsonl silent/prompts.jsonl silent/meta.json silent/feats.npz \
           progress.log status.json pip_freeze_R.txt; do
    [ -e "$REP/$f" ] && files+=("$f")
  done
  (cd "$REP" && tar -czf results.tgz "${files[@]}" stage_*.log) && ls -la "$REP/results.tgz"
}

run_stages() {
  local reserve=$((GEN_OVERRUN_S + 600 + N_READ_MAX * 35 / 100 + READ_LOAD_S + FETCH_RESERVE_S))
  export GEN_DEADLINE=$((CAP_END_EPOCH - reserve))
  stage env        3600 0 step_env12
  stage weights    5400 0 step_weights
  stage selftest   1800 0 step_selftest18
  stage realcheck    60 0 step_realcheck
  stage adapter      60 0 step_adaptercheck
  local gen_to
  gen_to=$((GEN_DEADLINE - $(date +%s) + GEN_OVERRUN_S)); [ "$gen_to" -ge "$GEN_OVERRUN_S" ] || gen_to=$GEN_OVERRUN_S
  stage generate "$gen_to" 1 step_gen18 0,4
  stage gate        300 0 step_gate18
  stage package_gen 600 0 step_package18
  export READ_DEADLINE=$((CAP_END_EPOCH - FETCH_RESERVE_S))
  local read_to=$((READ_DEADLINE - $(date +%s) + 900)); [ "$read_to" -ge 900 ] || read_to=900
  stage read     "$read_to" 0 step_read18 0,4
  stage package     600 0 step_package18
}
