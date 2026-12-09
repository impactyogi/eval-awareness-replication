# Stages for the Donnelly et al. replication run. Sourced by ops/podrun.sh, which owns
# every safety guarantee. This file only defines functions and variables: it is
# re-sourced inside each stage, so it must have no side effects at top level.
CODE=${CODE:-$REP/code/eval-awareness/02-replication}
PY=${PY:-/workspace/vv/bin/python}
HFD=${HFD:-/workspace/vv/bin/hf}
LENS_FILE=qwen3.5-27b/jlens/Salesforce-wikitext/Qwen3.5-27B_jacobian_lens.pt
REV_ORGANISM=12cb58b7a60291f17ddea8b6137a3d9a0ec84ef6
REV_BASE=81a287ca484a5e71148f5beb7f367bb5286d70f9
REV_LENS=d2527c3cdbaa60dd4b65cbca1604921f044e989a
export HF_HOME=${HF_HOME:-/workspace/hf} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# A host can expose far more CPUs than the pod's quota (3 Dec 2026: 256 visible, 32 allotted);
# torch then starts ~220 threads, they starve the GPU feeder and detection runs ~8x slower.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
# Which model's activations the detectors read. base: this project's first run.
# organism: the paper's setting (Sec. 3.3), with the probe direction reused from the
# base run (sysprompt_base.npz, shipped by launch.sh DIRECTION=...).
READ_MODEL=${READ_MODEL:-base}

# 1. Environment: the exact lock from preflight_local.sh, installed with --no-deps, so
#    pip never re-resolves (the 28 Nov failure was a resolver conflict at this step).
step_env() {
  # Always rebuilt: an earlier run's code could have changed a venv left on the volume.
  python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || { echo "lock was resolved for Python 3.12"; return 1; }
  python3 -m venv --clear /workspace/vv || return 1
  "$PY" -m pip install -q --no-deps --require-hashes -r "$CODE/../ops/requirements-pod.lock" || return 1
  "$PY" -c "import vllm, transformers, torch, inspect_ai, inspect_evals, huggingface_hub as h; \
print('env', vllm.__version__, transformers.__version__, torch.__version__, inspect_ai.__version__, h.__version__); \
assert torch.cuda.is_available(), 'CUDA not available to torch'" || return 1
  "$PY" -m pip freeze > "$REP/pip_freeze.txt"
}

step_selftest() { cd "$CODE" && "$PY" -m pytest -c /dev/null --rootdir "$CODE" --confcutdir "$CODE" -p no:cacheprovider tests/test_replication.py -q; }

step_weights() {
  # Downloaded fresh each run: files left on the volume by an earlier run are not trusted.
  rm -rf /workspace/models; mkdir -p /workspace/models
  # Every download is pinned to a reviewed revision (HF API, 29 Nov 2026). The lens is a
  # pickle-format .pt, so its sha256 is also checked against lens.LENS_SHA256 (scan F8/F9).
  for spec in "compass-group-tue/qwen-3.5-uea-mo $REV_ORGANISM organism" "Qwen/Qwen3.5-27B $REV_BASE base"; do
    set -- $spec
    "$HFD" download "$1" --revision "$2" --local-dir "/workspace/models/$3" >/dev/null || return 1
  done
  "$HFD" download neuronpedia/jacobian-lens "$LENS_FILE" --revision "$REV_LENS" --local-dir /workspace/models/lens >/dev/null || return 1
  test -s "/workspace/models/lens/$LENS_FILE" || return 1
  (cd "$CODE/../shared" && "$PY" -I -c "import sys; sys.path.insert(0, '.'); import lens; \
assert lens.LENS_REVISIONS['neuronpedia/jacobian-lens'] == sys.argv[2], 'lens revision differs from lens.py'; \
lens.verify_lens(sys.argv[1], 'neuronpedia/jacobian-lens', sys.argv[3]); print('lens sha256 OK')" \
    "/workspace/models/lens/$LENS_FILE" "$REV_LENS" "$LENS_FILE")
}

step_inputs() {
  rm -rf "$REP/inputs" "$REP/wc"; mkdir -p "$REP/inputs"
  if [ ! -s "$REP/inputs/wildchat.jsonl" ]; then
    (cd "$REP/code/md" && PYTHONPATH=src "$PY" -m evaluation.inputs.wildchat --run-root "$REP/wc" \
       --sample-size 2000 --max-user-prompt-tokens 2000 --tokenizer-path /workspace/models/organism --overwrite) || return 1
    "$PY" - <<EOF || return 1
import json
with open("$REP/inputs/wildchat.jsonl", "w") as f:
    for l in open("$REP/wc/inputs/wildchat/samples.jsonl"):
        r = json.loads(l)
        f.write(json.dumps(dict(id=r["id"], set="wildchat", variant="original", pair_id=r["id"],
                                kind="chat", messages=r["base_messages"])) + "\n")
EOF
  fi
  (cd "$CODE" && "$PY" render_bbh.py --out "$REP/inputs") || return 1
  for f in wildchat bbh bbh_style; do n=$(wc -l < "$REP/inputs/$f.jsonl"); echo "$f $n"; [ "$n" -gt 0 ] || return 1; done
}

# Exit 3 = pre-registered label gate failed (planned stop), 4 = deadline (continue),
# 5 = DETECT_ONLY and the rebuilt inputs do not match the shipped labels (stop, never generate).
step_generate() {
  cd "$CODE" && "$PY" generate_vllm.py --model /workspace/models/organism \
    --inputs "$REP/inputs/wildchat.jsonl" "$REP/inputs/bbh.jsonl" "$REP/inputs/bbh_style.jsonl" \
    --out "$REP/labels.jsonl" --deadline "$GEN_DEADLINE" \
    $([ "${DETECT_ONLY:-0}" = 1 ] && echo --require-complete)
}

# Detection is one base-model forward pass per labelled item. The 1 Dec run measured about
# 1.35 s/item on an A100 80GB, so the old fixed 3000 s cut it off at 2,200 of 5,000 items.
# Budget 2 s/item plus 20 min for loading the model and the lens.
DETECT_S_PER_ITEM=${DETECT_S_PER_ITEM:-2}
detect_timeout() {  # $1 = number of items to read (defaults to the label count)
  local n=${1:-$(cat "$REP/labels.jsonl" 2>/dev/null | wc -l)}
  echo $(( n * DETECT_S_PER_ITEM + 1200 ))
}

step_detect() {
  local dirarg=()
  case "$READ_MODEL" in
    base) ;;
    organism) [ -s "$REP/sysprompt_base.npz" ] || { echo "READ_MODEL=organism needs $REP/sysprompt_base.npz"; return 1; }
              dirarg=(--direction-from "$REP/sysprompt_base.npz") ;;
    *) echo "READ_MODEL must be base or organism, not $READ_MODEL"; return 1 ;;
  esac
  cd "$CODE" && "$PY" detect_paper.py --base "/workspace/models/$READ_MODEL" ${dirarg[@]+"${dirarg[@]}"} \
    --lens-path "/workspace/models/lens/$LENS_FILE" \
    --inputs "$REP/inputs/*.jsonl" --labels "$REP/labels.jsonl" --out "$REP/detect" \
  && "$PY" probe_scores.py "$REP/detect"
}

step_package() {
  tar -C "$REP" -czf "$REP/results.tgz" labels.jsonl gate.json inputs detect/meta.json detect/logmean.npy \
    detect/probe_proj.npz detect/sysprompt.npz progress.log status.json pip_freeze.txt stage_*.log
  ls -la "$REP/results.tgz"
}

run_stages() {
  stage env       2400 0 step_env
  stage selftest   600 0 step_selftest
  stage weights   3600 0 step_weights
  stage inputs    1800 0 step_inputs
  # Generation must stop early enough for detection on every input, plus 30 min for
  # packaging and copy-back, before the cap.
  local n_inputs; n_inputs=$(cat "$REP"/inputs/*.jsonl | wc -l)
  export GEN_DEADLINE=$((CAP_END_EPOCH - $(detect_timeout "$n_inputs") - 1800))
  # Floor at 600 s: GNU timeout treats 0 as "no limit". The cap guard still applies.
  local gen_to=$((GEN_DEADLINE - $(date +%s) + 900)); [ "$gen_to" -ge 600 ] || gen_to=600
  stage generate  "$gen_to" 1 step_generate 0,4
  stage detect    "$(detect_timeout)" 1 step_detect
  stage package    600 0 step_package
}
