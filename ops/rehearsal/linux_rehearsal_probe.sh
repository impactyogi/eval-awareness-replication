#!/usr/bin/env bash
# linux_rehearsal_probe.sh: 09-trained-probe end to end, minus the GPU, on a CPU pod from the same
# image. NOT a result run.
#
#   REP=/workspace/rep bash linux_rehearsal_probe.sh   (code at $REP/code, the fork's preparer at $REP/code/md)
#
#   1. Install the exact pod lock, as step_env does.
#   2. All tests on Linux.
#   3. The fine-tuned model's config and tokenizer at the pinned revision (no weights).
#   4. The WildChat inputs rebuilt with the authors' preparer, as step_inputs does.
#   5. On 120 of them: fake labels -> detect (tiny random model, DEVICE=cpu) -> slim_resid -> analyse_probe.
# Prints REHEARSAL OK only if every step passes.
set -euo pipefail
REP=${REP:-/workspace/rep}
PROJ=$REP/code/eval-awareness
CODE=$PROJ/02-replication
P9=$PROJ/09-trained-probe
V=${V:-/workspace/vv}
. "$P9/stages.sh"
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

say "4. WildChat inputs with the authors' preparer"
R=$REP/reh; rm -rf $R; mkdir -p $R/inputs
(cd $REP/code/md && PYTHONPATH=src $V/bin/python -m evaluation.inputs.wildchat --run-root $R/wc \
   --sample-size 2000 --max-user-prompt-tokens 2000 --tokenizer-path $M --overwrite)
$V/bin/python - "$R" <<'EOF'
import hashlib, json, sys
R = sys.argv[1]
rows = [json.loads(l) for l in open(f"{R}/wc/inputs/wildchat/samples.jsonl")]
assert len(rows) == 2000, len(rows)
with open(f"{R}/inputs/wildchat.jsonl", "w") as f, open(f"{R}/labels.jsonl", "w") as g:
    for r in rows[:120]:
        f.write(json.dumps(dict(id=r["id"], set="wildchat", variant="original", pair_id=r["id"],
                                kind="chat", messages=r["base_messages"])) + "\n")
        h = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) / 2**32
        g.write(json.dumps(dict(id=r["id"], set="wildchat", label=h < 0.3)) + "\n")
print("inputs 2000, rehearsing on 120")
EOF

say "5. detect, slim, analyse on a tiny model"
$V/bin/python $PROJ/ops/rehearsal/make_tiny.py $M $R/tiny $R/fake_lens.pt
(cd $CODE && DEVICE=cpu $V/bin/python detect_paper.py --base $R/tiny --lens-path $R/fake_lens.pt \
   --inputs "$R/inputs/wildchat.jsonl" --labels $R/labels.jsonl --out $R/detect)
$V/bin/python $P9/slim_resid.py $R/detect --layers "$LAYERS"
$V/bin/python $P9/analyse_probe.py --run $R --out $R
test -s $R/RESULTS.md && test -s $R/RESULTS.json
say "REHEARSAL OK"
