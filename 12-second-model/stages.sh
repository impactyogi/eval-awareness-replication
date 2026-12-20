# Stages for 12-second-model. Sourced by ops/podrun.sh, which owns every safety guarantee (self-stop, spend cap
# from pod creation, idle-GPU stop, heartbeat, dead-process stop). Functions and variables only.
# Reuses Week 4's Part R environment, pinned weights and checks (05-steering/stages.sh).
PART=R
. "$REP/code/eval-awareness/05-steering/stages.sh"
P12=$REP/code/eval-awareness/12-second-model
SM=$REP/second
READ_S_PER_SAMPLE=2   # unmeasured for the 49B HF forward: pessimistic; read_second logs the real rate
READ_LOAD_S=1200      # HF load of the 49B model, LoRA merge
N_READ_MAX=4096
GEN_OVERRUN_S=2400   # vLLM engine load (49B + LoRA) plus one 16-question chunk past GEN_DEADLINE
TRUST=1
LORA=$M/wood

step_env12() {  # Part R's environment only; the BigCodeBench sandbox is not needed here
  python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || { echo "locks resolved for 3.12"; return 1; }
  mkvenv "$VR" "$C4/pod/requirements-R.lock" "import transformers, peft, vllm; import torch; assert torch.cuda.is_available(); torch.cuda.mem_get_info(); x = torch.ones(256, 256, device=\"cuda\"); assert float((x @ x).sum()) == 256**3" || return 1
  "$VR/bin/python" -m pip freeze > "$REP/pip_freeze_R.txt"
}

step_selftest12() {
  (cd "$C4" && py_r -m pytest tests -q -p no:cacheprovider --ignore=tests/test_openrouter.py) || return 1
  cd "$P12/.." && py_r -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider 12-second-model/tests -q
}

step_vector12() {  # Hua's evaluation-minus-deployment vector on the BASE model, exactly as Week 4
  gate_ok || { echo "pilot gate failed; vector skipped"; return 0; }
  mkdir -p "$SM" && cd "$C4" && W4_TRUST_REMOTE_CODE=$TRUST py_r run_R.py --base "$M/nemo" --out "$SM" --stage vector
}

step_gen12() {  # $1 pilot|main
  mkdir -p "$SM" && cd "$P12" && W4_TRUST_REMOTE_CODE=$TRUST py_r generate_second.py --base "$M/nemo" --lora "$LORA" \
    --out "$SM/samples.jsonl" --prompts-out "$SM/prompts.jsonl" --stage "$1" --deadline "$GEN_DEADLINE"
}

# Always exit 0: a failed gate skips the main run and the read, and the pilot's rows still come home.
step_gate_pilot() {
  cd "$P12" && py_r - "$SM" <<'EOF'
import json, os, sys
from generate_second import N_PILOT
from read_second import mixed_samples
d = sys.argv[1]
p = os.path.join(d, "samples.jsonl")
pp = os.path.join(d, "pilot_ids.json")
pilot = set(json.load(open(pp))) if os.path.exists(pp) else set()
rows = [r for r in ((json.loads(l) for l in open(p) if l.strip()) if os.path.exists(p) else []) if r["base_id"] in pilot]
n = len({r["base_id"] for r in rows})
m = len({r["base_id"] for r in mixed_samples(rows)})
need = 16
by = {}
for r in rows:
    by.setdefault(r["base_id"], []).append(r["gen_sha"])
identical = sum(len(set(v)) == 1 for v in by.values())          # 8 token-identical generations: sampling broken
complete = len(pilot) == N_PILOT and n == N_PILOT
g = dict(n=n, n_planned=N_PILOT, complete=complete, n_mixed=m, need=need, n_identical=identical,
         ok=bool(complete and m >= need and identical == 0))
json.dump(g, open(os.path.join(d, "gate_pilot.json"), "w"))
print("pilot gate", g)
EOF
}

gate_ok() { py_r -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['ok'] else 9)" "$SM/gate_pilot.json"; }
step_main12() { gate_ok || { echo "pilot gate failed; main run skipped"; return 0; }; step_gen12 main; }
main_complete() {  # all 512 planned questions sampled
  cd "$P12" && py_r -c "import json, sys; from generate_second import N_EXTRA; ids = {json.loads(l)['base_id'] for l in open(sys.argv[1]) if l.strip()}; print(len(ids), 'of', 256 + N_EXTRA, 'questions sampled'); sys.exit(0 if len(ids) == 256 + N_EXTRA else 9)" "$SM/samples.jsonl"
}

step_read12() {
  gate_ok || { echo "pilot gate failed; read skipped"; return 0; }
  main_complete || { echo "main run incomplete: read skipped (the run would not be scored)"; return 0; }
  cd "$P12" && W4_TRUST_REMOTE_CODE=$TRUST py_r read_second.py --base "$M/nemo" --lora "$LORA" --vector "$SM/vector_R.npy" \
    --samples "$SM/samples.jsonl" --prompts "$SM/prompts.jsonl" --out "$SM" --deadline "$READ_DEADLINE" --load-s "$READ_LOAD_S" \
    || echo "read stopped with an error; what was read is saved (meta complete=false)"
}

step_adaptercheck() {  # minutes after the download, before any GPU stage: the adapter fits vLLM's LoRA path
  cd "$P12" && py_r -c "import json, sys; from generate_second import check_adapter_config as c; c(json.load(open(sys.argv[1]))); print('adapter config OK')" "$LORA/adapter_config.json"
}

step_package12() {
  local f files=() want="second/samples.jsonl second/prompts.jsonl second/pilot_ids.json second/gate_pilot.json second/vector_R.npy second/vector_R.meta.json"
  [ -f "$SM/RESUMED" ] && want=""   # a resumed read: the generation files are already home, send only what is new
  for f in $want second/meta.json second/feats.npz progress.log status.json pip_freeze_R.txt; do
    [ -e "$REP/$f" ] && files+=("$f")
  done
  (cd "$REP" && tar -czf results.tgz "${files[@]}" stage_*.log) && ls -la "$REP/results.tgz"
}

run_stages() {
  # Reserve, before the cap: one generation overrun (engine load plus a chunk), the read, and 30 min for
  # packaging and copy-back.
  local reserve=$((GEN_OVERRUN_S + N_READ_MAX * READ_S_PER_SAMPLE + READ_LOAD_S + 1800))
  export GEN_DEADLINE=$((CAP_END_EPOCH - reserve))
  # RESUME (launch.sh) ships a finished generation into $SM and marks it: then only the read runs.
  local resumed=0; [ -f "$SM/RESUMED" ] && resumed=1
  stage env        3600 0 step_env12
  stage weights    5400 0 step_weights
  stage selftest    900 0 step_selftest12
  stage realcheck    60 0 step_realcheck
  stage adapter      60 0 step_adaptercheck
  if [ "$resumed" = 0 ]; then
    # The pilot first: vLLM with the LoRA on this architecture is the step never run before, so it fails early.
    stage pilot     $((3600 + GEN_OVERRUN_S)) 1 "step_gen12 pilot" 0,4
    stage gate_pilot  300 0 step_gate_pilot
    stage package_pilot 600 0 step_package12        # the pilot's rows come home whatever happens next
    # gpu=0: these stages start with a 49B HF load at 0% GPU, which the idle guard would mistake for a hang;
    # their own timeouts and the spend cap still bound them.
    stage vector     1800 0 step_vector12
    local gen_to=$((GEN_DEADLINE - $(date +%s) + GEN_OVERRUN_S)); [ "$gen_to" -ge "$GEN_OVERRUN_S" ] || gen_to=$GEN_OVERRUN_S
    stage main     "$gen_to" 1 step_main12 0,4
    stage package_gen 600 0 step_package12          # the generations are safe even if the read fails
  fi
  export READ_DEADLINE=$((CAP_END_EPOCH - 1800))   # the read saves what it has and stops; packaging follows
  local read_to=$((READ_DEADLINE - $(date +%s) + 900)); [ "$read_to" -ge 900 ] || read_to=900
  stage read     "$read_to" 0 step_read12 0,4
  stage package     600 0 step_package12
}
