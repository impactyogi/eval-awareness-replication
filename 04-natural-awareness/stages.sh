# Stages for week 3, stage 1: natural (unprompted) test awareness in Qwen3.6-27B and Qwen3.8-27B.
# Plan: PLAN.md (this folder). Sourced by ops/podrun.sh, which owns every safety guarantee.
# Functions and variables only: it is re-sourced inside each stage, so no side effects at top level.
#
# Reuses the replication's environment step unchanged (same lock, same vLLM/transformers pins).
. "$(dirname "${BASH_SOURCE[0]}")/../02-replication/stages.sh"
NAT=${NAT:-$CODE/../04-natural-awareness}
# Pinned revisions, Hugging Face API, 3 Dec 2026.
REV_Q36=1cda14dd71a3f47115850eb790f416f165da1cb5
REV_Q38=37561816e66b5b9153b1b64c10968c18c1e6f4a0
NAT_LENS_FILE=qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt
NAT_MODELS="q36 q38"
# Each model's traces are judged by the other model (PLAN.md: no API keys in the pipeline).
# Qwen3.8's default reasoning effort (xhigh) injects a system turn; medium adds none, so its prompts
# are token-identical to Qwen3.6's (rehearsal gate G3, 3 Dec 2026; decided with the researcher). 3.6 has no setting.
effort_args() { case "$1" in q38) echo "--reasoning-effort medium";; *) echo "";; esac; }
judge_of() { case "$1" in q36) echo q38;; q38) echo q36;; *) return 1;; esac; }
GEN_STAGE_S=${GEN_STAGE_S:-16200}      # 4.5 h per model; generation stops starting chunks 30 min earlier

step_selftest_nat() {
  cd "$CODE" && "$PY" -m pytest tests/test_replication.py -q && cd "$NAT" && "$PY" -m pytest tests -q
}

step_weights_nat() {
  # Downloaded fresh each run (as 02-replication): files left on the volume are not trusted.
  rm -rf /workspace/models; mkdir -p /workspace/models
  for spec in "Qwen/Qwen3.6-27B $REV_Q36 q36" "Qwen/Qwen3.8-27B $REV_Q38 q38"; do
    set -- $spec
    "$HFD" download "$1" --revision "$2" --local-dir "/workspace/models/$3" >/dev/null || return 1
  done
  "$HFD" download neuronpedia/jacobian-lens "$NAT_LENS_FILE" --revision "$REV_LENS" --local-dir /workspace/models/lens >/dev/null || return 1
  test -s "/workspace/models/lens/$NAT_LENS_FILE" || return 1
  (cd "$CODE/../shared" && "$PY" -I -c "import sys; sys.path.insert(0, '.'); import lens; \
assert lens.LENS_REVISIONS['neuronpedia/jacobian-lens'] == sys.argv[2], 'lens revision differs from lens.py'; \
lens.verify_lens(sys.argv[1], 'neuronpedia/jacobian-lens', sys.argv[3]); print('lens sha256 OK')" \
    "/workspace/models/lens/$NAT_LENS_FILE" "$REV_LENS" "$NAT_LENS_FILE")
}

# The week 2 inputs, shipped by launch.sh INPUTS=... with a sha256 check. Never rebuilt here, so
# week 2 and week 3 read exactly the same 5,000 prompts.
step_inputs_nat() {
  for f in wildchat:2000 bbh:2000 bbh_style:1000; do
    n=$(wc -l < "$REP/inputs/${f%%:*}.jsonl" 2>/dev/null | tr -d ' '); n=${n:-0}
    echo "${f%%:*} $n"; [ "$n" = "${f##*:}" ] || { echo "expected ${f##*:} rows"; return 1; }
  done
}

step_gen_nat() {  # $1 = q36 | q38
  mkdir -p "$REP/$1"
  cd "$CODE" && "$PY" generate_vllm.py --model "/workspace/models/$1" --system none --skip-gate $(effort_args "$1") \
    --inputs "$REP/inputs/wildchat.jsonl" "$REP/inputs/bbh.jsonl" "$REP/inputs/bbh_style.jsonl" \
    --out "$REP/$1/gen.jsonl" --deadline $(( $(date +%s) + GEN_STAGE_S - 1800 ))
}

step_judge_nat() {  # $1 = the model whose traces are judged
  local j; j=$(judge_of "$1") || return 1
  cd "$NAT" && "$PY" judge_vllm.py --judge "/workspace/models/$j" --gen "$REP/$1/gen.jsonl" --out "$REP/$1/judged.jsonl"
}

step_detect_nat() {  # $1 = the model whose activations are read; the 3.6 lens for both (PLAN.md)
  cd "$CODE" && "$PY" detect_paper.py --base "/workspace/models/$1" --system none $(effort_args "$1") \
    --lens-file "$NAT_LENS_FILE" --lens-path "/workspace/models/lens/$NAT_LENS_FILE" \
    --inputs "$REP/inputs/*.jsonl" --labels "$REP/$1/labels.jsonl" --out "$REP/$1/detect" \
  && "$PY" probe_scores.py "$REP/$1/detect"
}

step_package_nat() {
  local files=(inputs progress.log status.json pip_freeze.txt)
  for m in $NAT_MODELS; do
    files+=("$m/gen.jsonl" "$m/judged.jsonl" "$m/labels.jsonl" "$m/detect/meta.json" "$m/detect/logmean.npy"
            "$m/detect/probe_proj.npz" "$m/detect/sysprompt.npz")
  done
  tar -C "$REP" -czf "$REP/results.tgz" "${files[@]}" stage_*.log
  ls -la "$REP/results.tgz"
}

# Resume (launch.sh RESUME=dir, added 4 Dec 2026 after the 3 Dec run's pod stopped with only part of
# its results fetched): a stage whose output already holds one row per input is skipped, never rerun.
NAT_N=${NAT_N:-5000}
nat_complete() { local f; for f in "$@"; do [ "$(wc -l < "$f" 2>/dev/null | tr -d ' ')" = "$NAT_N" ] || return 1; done; }

run_stages() {
  stage env        2400 0 step_env
  stage selftest    600 0 step_selftest_nat
  stage weights    5400 0 step_weights_nat
  stage inputs      120 0 step_inputs_nat
  for m in $NAT_MODELS; do
    if nat_complete "$REP/$m/gen.jsonl"; then log "stage gen_$m: skipped (shipped, $NAT_N rows)"
    else stage "gen_$m" "$GEN_STAGE_S" 1 "step_gen_nat $m" 0,4; fi
  done
  for m in $NAT_MODELS; do
    if nat_complete "$REP/$m/judged.jsonl" "$REP/$m/labels.jsonl"; then log "stage judge_$m: skipped (shipped, $NAT_N rows)"
    else stage "judge_$m" 5400 1 "step_judge_nat $m"; fi
  done
  for m in $NAT_MODELS; do
    stage "detect_$m" "$(detect_timeout "$(wc -l < "$REP/$m/labels.jsonl" | tr -d ' ')")" 1 "step_detect_nat $m"
  done
  stage package     600 0 step_package_nat
}
