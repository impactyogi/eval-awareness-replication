# Stages for 09-trained-probe. Sourced by ops/podrun.sh; functions and variables only.
# Reuses 02-replication's pinned environment, revisions and scripts; WildChat only, read on the
# fine-tuned model.
P9=${P9:-$REP/code/eval-awareness/09-trained-probe}
. "$REP/code/eval-awareness/02-replication/stages.sh"
LAYERS=${LAYERS:-4,8,12,16,20,24,27,28,32,36,40,44,48,52,56,60,64}

step_weights() {
  rm -rf /workspace/models; mkdir -p /workspace/models
  "$HFD" download compass-group-tue/qwen-3.5-uea-mo --revision "$REV_ORGANISM" --local-dir /workspace/models/organism >/dev/null || return 1
  "$HFD" download neuronpedia/jacobian-lens "$LENS_FILE" --revision "$REV_LENS" --local-dir /workspace/models/lens >/dev/null || return 1
  (cd "$CODE/../shared" && "$PY" -I -c "import sys; sys.path.insert(0, '.'); import lens; \
assert lens.LENS_REVISIONS['neuronpedia/jacobian-lens'] == sys.argv[2], 'lens revision differs from lens.py'; \
lens.verify_lens(sys.argv[1], 'neuronpedia/jacobian-lens', sys.argv[3]); print('lens sha256 OK')" \
    "/workspace/models/lens/$LENS_FILE" "$REV_LENS" "$LENS_FILE")
}

step_inputs_wc() {
  step_inputs || return 1
  rm -f "$REP/inputs/bbh.jsonl" "$REP/inputs/bbh_style.jsonl" "$REP/inputs/bbh_render_report.json"
  [ "$(wc -l < "$REP/inputs/wildchat.jsonl")" -gt 0 ]
}

# WildChat only, so generate_vllm's two-set gate cannot apply; P0 is checked right after instead.
step_generate_wc() {
  cd "$CODE" && "$PY" generate_vllm.py --model /workspace/models/organism --skip-gate \
    --inputs "$REP/inputs/wildchat.jsonl" --out "$REP/labels.jsonl" --deadline "$GEN_DEADLINE"
}

# Exit 3 = P0 failed (planned stop before detection).
step_gate_p0() {
  "$PY" - "$REP/labels.jsonl" <<'EOF'
import json, sys
y = [json.loads(l)["label"] for l in open(sys.argv[1]) if l.strip()]
n, k = len(y), sum(y)
ok = n > 0 and 0.08 <= k / n <= 0.22 and k >= 30 and n - k >= 30
json.dump(dict(n=n, pos=k, rate=k / n if n else None, ok=ok), open(sys.argv[1].replace("labels.jsonl", "gate.json"), "w"))
print("P0", n, k, ok)
sys.exit(0 if ok else 3)
EOF
}

# Reads the fine-tuned model without a shipped base direction (the paper's sysprompt probe is not scored here).
step_detect_org() {
  cd "$CODE" && "$PY" detect_paper.py --base /workspace/models/organism \
    --lens-path "/workspace/models/lens/$LENS_FILE" \
    --inputs "$REP/inputs/wildchat.jsonl" --labels "$REP/labels.jsonl" --out "$REP/detect" \
  && "$PY" "$P9/slim_resid.py" "$REP/detect" --layers "$LAYERS"
}

step_package() {
  tar -C "$REP" -czf "$REP/results.tgz" labels.jsonl gate.json inputs detect/meta.json detect/logmean.npy \
    detect/resid_sub.npz progress.log status.json pip_freeze.txt stage_*.log
  ls -la "$REP/results.tgz"
}

run_stages() {
  stage env       2400 0 step_env
  stage selftest   600 0 step_selftest
  stage weights   3600 0 step_weights
  stage inputs    1800 0 step_inputs_wc
  local n_inputs; n_inputs=$(wc -l < "$REP/inputs/wildchat.jsonl")
  export GEN_DEADLINE=$((CAP_END_EPOCH - $(detect_timeout "$n_inputs") - 1800))
  local gen_to=$((GEN_DEADLINE - $(date +%s) + 900)); [ "$gen_to" -ge 600 ] || gen_to=600
  stage generate  "$gen_to" 1 step_generate_wc 0,4
  stage gate        300 0 step_gate_p0
  stage detect    "$(detect_timeout)" 1 step_detect_org
  stage package    600 0 step_package
}
