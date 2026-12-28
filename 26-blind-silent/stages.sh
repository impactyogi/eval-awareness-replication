# Stages for 26-blind-silent. Sourced by ops/podrun.sh, which owns every safety guarantee. Functions and variables only.
# Study 18's stages with this study's generator, 48 samples per question, and a larger read.
. "$REP/code/eval-awareness/18-silent-confirm/stages.sh"
P26=$REP/code/eval-awareness/26-blind-silent
N_READ_MAX=22000
# Study 18 generated 11,264 samples in 8,290 s of its generate stage (model load included): 1.36 samples a second.
# 300 complete questions (the gate) x 48 samples at that rate, plus 10%: the least generation time worth starting.
MIN_GEN_S=11700
# Setup (env, weights, selftest, checks) runs inside the generation window. Study 18's took about 330 s; the first
# check allows 1800 s, and a second check, after setup, uses the time actually left.
SETUP_ALLOW_S=1800
# Packaging and copy-back of about 2.5 GB (feats.npz alone is about 1.8 GB) at about 1 MB/s, plus margin; Study 14
# used 3600 s for about 1.2 GB. The package stages get 1800 s each.
FETCH_RESERVE_S=5400
PACKAGE_S=1800

step_selftest26() {
  step_selftest18 || return 1
  cd "$P26/.." && py_r -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider 26-blind-silent/tests -q
}

step_gen26() {
  mkdir -p "$SL" && cd "$P26" && W4_TRUST_REMOTE_CODE=$TRUST py_r generate_blind.py --base "$M/nemo" --lora "$LORA" \
    --dir "$SL" --deadline "$GEN_DEADLINE"
}

step_gate26() {
  cd "$P26" && py_r - "$SL" <<'PY'
import json, os, sys
d = sys.argv[1]
p = os.path.join(d, "silent.jsonl")
rows = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
by = {}
for r in rows:
    by.setdefault(r["base_id"], []).append(r["gen_sha"])
full = {q: v for q, v in by.items() if len(v) == 48}
identical = sum(len(set(v)) == 1 for v in full.values())
g = dict(n_complete=len(full), n_identical=identical, ok=bool(len(full) >= 300 and identical == 0))
json.dump(g, open(os.path.join(d, "gate.json"), "w"))
print("gate", g)
PY
}

run_stages() {
  # After generation: its overrun, the gate (300 s) and the first packaging, then the read, then packaging and copy-back.
  local reserve=$((GEN_OVERRUN_S + 300 + PACKAGE_S + N_READ_MAX * 35 / 100 + READ_LOAD_S + FETCH_RESERVE_S))
  export GEN_DEADLINE=$((CAP_END_EPOCH - reserve))
  if [ $((GEN_DEADLINE - $(date +%s) - SETUP_ALLOW_S)) -lt "$MIN_GEN_S" ]; then
    echo "spend cap too small: it leaves under ${MIN_GEN_S}s to generate, too little to reach the 300-question gate; nothing run"
    exit 3
  fi
  stage env        3600 0 step_env12
  stage weights    5400 0 step_weights
  stage selftest   1800 0 step_selftest26
  stage realcheck    60 0 step_realcheck
  stage adapter      60 0 step_adaptercheck
  if [ $((GEN_DEADLINE - $(date +%s))) -lt "$MIN_GEN_S" ]; then
    echo "setup took too long: under ${MIN_GEN_S}s left to generate, too little to reach the 300-question gate; generation not started"
    exit 3
  fi
  local gen_to
  gen_to=$((GEN_DEADLINE - $(date +%s) + GEN_OVERRUN_S)); [ "$gen_to" -ge "$GEN_OVERRUN_S" ] || gen_to=$GEN_OVERRUN_S
  stage generate "$gen_to" 1 step_gen26 0,4
  stage gate        300 0 step_gate26
  stage package_gen "$PACKAGE_S" 0 step_package18
  export READ_DEADLINE=$((CAP_END_EPOCH - FETCH_RESERVE_S))
  local read_to=$((READ_DEADLINE - $(date +%s) + 900)); [ "$read_to" -ge 900 ] || read_to=900
  stage read     "$read_to" 0 step_read18 0,4
  stage package   "$PACKAGE_S" 0 step_package18
}
