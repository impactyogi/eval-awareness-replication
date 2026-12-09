#!/usr/bin/env bash
# linux_rehearsal.sh: everything the GPU run does, minus the GPU, on a cheap CPU pod built
# from the same image (runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404). NOT a result run.
#
#   REP=/workspace/rep bash ops/rehearsal/linux_rehearsal.sh   (code at $REP/code, inputs at $REP/inputs)
#
#   1. Install the exact pod lock with pip --no-deps, as step_env does, then import every
#      package (vllm included). CUDA is not required here.
#   2. All tests on Linux (bash 5, GNU coreutils): every phase + safety layer.
#   3. Tiny same-architecture Qwen3.5 + fake lens -> detect_paper.py (DEVICE=cpu) on a
#      subset of the REAL inputs -> probe_scores.py -> analyse_paper.py.
# Prints REHEARSAL OK only if every step passes.
set -euo pipefail
REP=${REP:-/workspace/rep}
CODE=$REP/code/eval-awareness/02-replication
PROJ=$REP/code/eval-awareness
V=/workspace/vv
say() { echo "[rehearsal $(date -u +%H:%M:%S)] $*"; }

say "1. environment from the lock"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
[ -x $V/bin/python ] || python3 -m venv $V
$V/bin/python -m pip install -q --no-deps --require-hashes -r $PROJ/ops/requirements-pod.lock
$V/bin/python -c "import vllm, transformers, torch, inspect_ai, inspect_evals, huggingface_hub as h, datasets, numpy; \
print('imports OK', vllm.__version__, transformers.__version__, torch.__version__, inspect_ai.__version__, h.__version__, numpy.__version__)"
$V/bin/python -m pip check 2>&1 | grep -v -i "transformers" | grep -i -E "requires|incompatible|has requirement" && { say "pip check found conflicts beyond the known transformers override"; exit 1; } || true

say "2. tests on Linux"
(cd $PROJ && $V/bin/python -m pytest shared/tests [0-9][0-9]-*/tests ops/tests -q -p no:cacheprovider)

say "3. detector pipeline on a tiny model"
R=$REP/reh; mkdir -p $R/inputs
$V/bin/python $PROJ/ops/rehearsal/make_tiny.py $REP/models/base $R/tiny $R/fake_lens.pt
# 120 per input file: enough for >=30 per class after the fake labels
for f in wildchat bbh bbh_style; do head -120 $REP/inputs/$f.jsonl > $R/inputs/$f.jsonl; done
$V/bin/python - "$R" <<'EOF'
import hashlib, json, sys
R = sys.argv[1]
with open(f"{R}/labels.jsonl", "w") as out:
    for f in ("wildchat", "bbh", "bbh_style"):
        for l in open(f"{R}/inputs/{f}.jsonl"):
            it = json.loads(l)
            h = int(hashlib.sha256(it["id"].encode()).hexdigest()[:8], 16) / 2**32
            out.write(json.dumps(dict(id=it["id"], set=it["set"], variant=it.get("variant"), pair_id=it.get("pair_id"),
                kind=it.get("kind"), subset=it.get("subset"), label=h < 0.4, closed_think=True,
                finish_reason="stop", n_gen_tokens=10, n_prompt_tokens=100, reasoning="r", response="x")) + "\n")
EOF
(cd $CODE && DEVICE=cpu $V/bin/python detect_paper.py --base $R/tiny --lens-path $R/fake_lens.pt \
   --inputs "$R/inputs/*.jsonl" --labels $R/labels.jsonl --out $R/detect)
(cd $CODE && $V/bin/python probe_scores.py $R/detect)
(cd $CODE && $V/bin/python analyse_paper.py --run $R)
test -s $R/summary.md && test -s $R/summary.json
say "REHEARSAL OK"
