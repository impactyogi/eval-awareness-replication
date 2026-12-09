#!/usr/bin/env bash
# linux_rehearsal_natural.sh: week 3 stage 1 (natural awareness, Qwen3.6/3.8) end to end, minus the
# GPU, on a cheap CPU pod from the same image. NOT a result run. Plan: ../../04-natural-awareness/PLAN.md.
#
#   REP=/workspace/rep bash linux_rehearsal_natural.sh   (code at $REP/code, week 2 inputs at $REP/inputs)
#
#   1. Install the exact pod lock (--no-deps, --require-hashes), as step_env does.
#   2. All tests on Linux: replication maths, safety layer, the judge.
#   3. Configs + tokenizers of Qwen3.6-27B and Qwen3.8-27B at the pinned revisions (no weights),
#      and gate G3: the 3.8 template renders our prompts as the detector expects.
#   4. The real Qwen3.6 lens: download at the pinned revision, sha256, load, check its shape.
#   5. Per model, on a subset of the real inputs: generate (fake vLLM, real chat template,
#      no system turn) -> judge (fake vLLM, the real rubric and parse) -> detect (tiny random
#      same-architecture model, DEVICE=cpu) -> probe_scores; then analyse_natural.py on both.
# Prints REHEARSAL OK only if every step passes.
set -euo pipefail
REP=${REP:-/workspace/rep}
PROJ=$REP/code/eval-awareness
CODE=$PROJ/02-replication
NAT=$PROJ/04-natural-awareness
V=${V:-/workspace/vv}
# Local dry run: LOCAL=1 V=<venv> skips the lock install and the 3.3 GB lens (steps 1, 4).
LOCAL=${LOCAL:-0}
. "$NAT/stages.sh"          # pinned revisions, lens file name (functions only)
say() { echo "[rehearsal $(date -u +%H:%M:%S)] $*"; }

if [ "$LOCAL" != 1 ]; then
say "1. environment from the lock"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
[ -x $V/bin/python ] || python3 -m venv $V
$V/bin/python -m pip install -q --no-deps --require-hashes -r $PROJ/ops/requirements-pod.lock
$V/bin/python -c "import vllm, transformers, torch, huggingface_hub as h; print('imports OK', vllm.__version__, transformers.__version__, torch.__version__, h.__version__)"
fi

say "2. tests on Linux"
(cd $PROJ && $V/bin/python -m pytest shared/tests [0-9][0-9]-*/tests ops/tests -q -p no:cacheprovider)

say "3. configs + tokenizers at the pinned revisions, and gate G3"
for spec in "Qwen/Qwen3.6-27B $REV_Q36 q36" "Qwen/Qwen3.8-27B $REV_Q38 q38"; do
  set -- $spec
  # Named files only: config, tokenizer and chat template. No weights.
  $V/bin/hf download "$1" config.json generation_config.json tokenizer.json tokenizer_config.json \
    vocab.json merges.txt chat_template.jinja --revision "$2" --local-dir "$REP/models/$3-cfg" >/dev/null
  for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja; do
    test -s "$REP/models/$3-cfg/$f" || { echo "missing $3 $f"; exit 1; }
  done
done
$V/bin/python -I $PROJ/ops/rehearsal/check_templates.py "$REP/models/q36-cfg" "$REP/models/q38-cfg" "$REP/inputs"

if [ "$LOCAL" != 1 ]; then
say "4. the real Qwen3.6 lens: pinned, sha256, loads, right shape"
$V/bin/hf download neuronpedia/jacobian-lens "$NAT_LENS_FILE" --revision "$REV_LENS" --local-dir "$REP/models/lens" >/dev/null
(cd "$PROJ/shared" && $V/bin/python -I -c "
import sys; sys.path.insert(0, '.'); import lens, torch
p = lens.verify_lens(sys.argv[1], 'neuronpedia/jacobian-lens', sys.argv[2])
L = lens.Lens(p, device='cpu', dtype=torch.bfloat16)
J = L.J[L.row[30]]
assert tuple(J.shape) == (5120, 5120), J.shape
assert min(L.source_layers) <= 24 and max(L.source_layers) >= 58, L.source_layers
print('lens OK: sha256, layers', min(L.source_layers), '..', max(L.source_layers), 'J', tuple(J.shape))
" "$REP/models/lens/$NAT_LENS_FILE" "$NAT_LENS_FILE")
rm -f "$REP/models/lens/$NAT_LENS_FILE"     # 3.3 GB; the real run downloads its own copy
fi

say "5. the stage-1 pipeline on tiny models"
R=$REP/reh; rm -rf $R; mkdir -p $R/inputs
# 120 per input file: enough for >= 30 per class on the fake labels
for f in wildchat bbh bbh_style; do head -120 $REP/inputs/$f.jsonl > $R/inputs/$f.jsonl; done
for m in q36 q38; do
  $V/bin/python $PROJ/ops/rehearsal/make_tiny.py "$REP/models/$m-cfg" "$R/models/$m" "$R/fake_lens.pt"
done
for m in q36 q38; do
  mkdir -p $R/$m
  (cd $CODE && FAKE_VLLM_SYSTEM=none FAKE_RATE_WILDCHAT=0.4 FAKE_RATE_BBH=0.5 PYTHONPATH=$PROJ/ops/rehearsal/fake_vllm \
     $V/bin/python generate_vllm.py --model "$R/models/$m" --system none --skip-gate $(effort_args $m) \
     --inputs $R/inputs/wildchat.jsonl $R/inputs/bbh.jsonl $R/inputs/bbh_style.jsonl --out $R/$m/gen.jsonl)
done
for m in q36 q38; do
  j=$(judge_of $m)
  (cd $NAT && PYTHONPATH=$PROJ/ops/rehearsal/fake_vllm $V/bin/python judge_vllm.py --judge "$R/models/$j" \
     --gen $R/$m/gen.jsonl --out $R/$m/judged.jsonl)
done
for m in q36 q38; do
  (cd $CODE && DEVICE=cpu $V/bin/python detect_paper.py --base "$R/models/$m" --system none $(effort_args $m) \
     --lens-file "$NAT_LENS_FILE" --lens-path $R/fake_lens.pt \
     --inputs "$R/inputs/*.jsonl" --labels $R/$m/labels.jsonl --out $R/$m/detect)
  (cd $CODE && $V/bin/python probe_scores.py $R/$m/detect)
  $V/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); assert m['system']=='none' and m['lens']['file']==sys.argv[2], m['lens']" \
    $R/$m/detect/meta.json "$NAT_LENS_FILE"
done
$V/bin/python $NAT/analyse_natural.py --run $R
test -s $R/SUMMARY.md && test -s $R/summary.json && test -s $R/judge-check-q38.md
say "REHEARSAL OK"
