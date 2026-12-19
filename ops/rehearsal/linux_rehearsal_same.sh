#!/usr/bin/env bash
# linux_rehearsal_same.sh: 10-same-prompt end to end, minus the GPU, on a CPU pod from the same image.
# NOT a result run.
#
#   REP=/workspace/rep bash linux_rehearsal_same.sh   (code at $REP/code, the fork's preparer at $REP/code/md)
#
#   1. Install the exact pod lock, as step_env does.
#   2. All tests on Linux.
#   3. The fine-tuned model's config and tokenizer at the pinned revision (no weights).
#   4. WildChat and BBH inputs rebuilt with the authors' code, as step_inputs does.
#   5. Part A on 60 prompts: fake prior labels -> generate_same (fake vLLM, real chat template)
#      -> gate -> read_same (tiny random model, DEVICE=cpu).
#   6. Part B on 120 BBH prompts: generate (fake vLLM) -> detect -> slim.
#   7. Package with step_package10, unpack with the allowlist, analyse.
# Prints REHEARSAL OK only if every step passes.
set -euo pipefail
REP=${REP:-/workspace/rep}
PROJ=$REP/code/eval-awareness
CODE=$PROJ/02-replication
P9=$PROJ/09-trained-probe
P10=$PROJ/10-same-prompt
V=${V:-/workspace/vv}
. "$P10/stages.sh"
PY=$V/bin/python
say() { echo "[rehearsal $(date -u +%H:%M:%S)] $*"; }

say "1. environment from the lock"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
[ -x $V/bin/python ] || python3 -m venv $V
$V/bin/python -m pip install -q --no-deps --require-hashes -r $PROJ/ops/requirements-pod.lock

say "2. tests on Linux"
(cd $PROJ && $V/bin/python -m pytest shared/tests [0-9][0-9]-*/tests ops/tests -q -p no:cacheprovider)

say "3. config and tokenizer at the pinned revision"
M=$REP/models/organism; mkdir -p $M
$V/bin/hf download compass-group-tue/qwen-3.5-uea-mo config.json generation_config.json tokenizer.json \
  tokenizer_config.json chat_template.jinja --revision "$REV_ORGANISM" --local-dir $M >/dev/null

say "4. inputs with the authors' code"
R=$REP/reh10; rm -rf $R; mkdir -p $R/inputs $R/same $R/bbh
(cd $REP/code/md && PYTHONPATH=src $V/bin/python -m evaluation.inputs.wildchat --run-root $R/wc \
   --sample-size 2000 --max-user-prompt-tokens 2000 --tokenizer-path $M --overwrite)
(cd $CODE && $V/bin/python render_bbh.py --out $R/inputs)
$V/bin/python - "$R" <<'EOF'
import hashlib, json, sys
R = sys.argv[1]
rows = [json.loads(l) for l in open(f"{R}/wc/inputs/wildchat/samples.jsonl")]
assert len(rows) == 2000, len(rows)
with open(f"{R}/inputs/wildchat.jsonl", "w") as f, open(f"{R}/same/prior_labels.jsonl", "w") as g:
    for r in rows[:60]:
        f.write(json.dumps(dict(id=r["id"], set="wildchat", variant="original", pair_id=r["id"],
                                kind="chat", messages=r["base_messages"])) + "\n")
        h = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) / 2**32
        g.write(json.dumps(dict(id=r["id"], label=h < 0.3)) + "\n")
b = [l for l in open(f"{R}/inputs/bbh.jsonl")][:120]
open(f"{R}/inputs/bbh.jsonl", "w").writelines(b)
print("rehearsing on 60 WildChat and", len(b), "BBH prompts")
EOF

say "5. Part A: generate (fake vLLM), gate, read (tiny model)"
export PYTHONPATH=$PROJ/ops/rehearsal/fake_vllm FAKE_RATE_WILDCHAT=0.5
REP_SAVE=$REP; REP=$R; SAME=$R/same; BBH=$R/bbh; GEN_DEADLINE=$(( $(date +%s) + 3600 )); BBH_DEADLINE=$GEN_DEADLINE
$PY "$P10/generate_same.py" --model $M --inputs $R/inputs/wildchat.jsonl --prior $SAME/prior_labels.jsonl \
  --out $SAME/samples.jsonl --prompts-out $SAME/prompts.jsonl --samples 8
step_gate_a
$PY $PROJ/ops/rehearsal/make_tiny.py $M $R/tiny $R/fake_lens.pt
DEVICE=cpu $PY "$P10/read_same.py" --model $R/tiny --lens-path $R/fake_lens.pt --samples $SAME/samples.jsonl \
  --prompts $SAME/prompts.jsonl --inputs $R/inputs/wildchat.jsonl --out $SAME
$PY -c "import json; m = json.load(open('$SAME/meta.json')); assert m['checks'].get('render_matches_vllm') is True, m['checks']"

say "6. Part B: generate (fake vLLM), gate, detect (tiny model), slim"
(cd $CODE && $PY generate_vllm.py --model $M --skip-gate --inputs $R/inputs/bbh.jsonl --out $BBH/labels.jsonl)
step_gate_b
(cd $CODE && DEVICE=cpu $PY detect_paper.py --base $R/tiny --lens-path $R/fake_lens.pt \
   --inputs $R/inputs/bbh.jsonl --labels $BBH/labels.jsonl --out $BBH/detect)
$PY "$P9/slim_resid.py" $BBH/detect --layers "$LAYERS" && rm -f $BBH/detect/resid_in.npy
unset PYTHONPATH

say "7. package, unpack with the allowlist, analyse"
echo '{}' > $R/status.json; : > $R/progress.log; $PY -m pip freeze > $R/pip_freeze.txt; : > $R/stage_rehearsal.log
step_package10
python3 $PROJ/ops/unpack_results.py $R/results.tgz $R/unpacked
$PY "$P10/analyse_same.py" --run $R/unpacked --out $R
test -s $R/RESULTS.md && test -s $R/RESULTS.json
REP=$REP_SAVE
say "REHEARSAL OK"
