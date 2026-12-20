# Stages for 10-same-prompt. Sourced by ops/podrun.sh; functions and variables only.
# Part A: 8 samples per selected WildChat prompt, read inside the reasoning. Part B: Study 9 on BBH.
# launch.sh LABELS= ships Study 9's labels (ids and labels only) to $REP/labels.jsonl for the selection.
P10=${P10:-$REP/code/eval-awareness/10-same-prompt}
. "$REP/code/eval-awareness/09-trained-probe/stages.sh"
SAME=$REP/same; BBH=$REP/bbh
READ_S_PER_SAMPLE=${READ_S_PER_SAMPLE:-1}
DETECT_S_PER_ITEM=1   # Study 9 detection: 2,000 items in 21 min; the timeout keeps a 2.5x margin
N_PLANNED=600

step_selftest10() {
  cd "$P10/.." && "$PY" -m pytest -c /dev/null --rootdir . --confcutdir . -p no:cacheprovider \
    02-replication/tests/test_replication.py 10-same-prompt/tests -q
}

step_prior() {
  mkdir -p "$SAME" "$BBH"
  [ -s "$REP/labels.jsonl" ] || { echo "no shipped Study 9 labels"; return 1; }
  mv "$REP/labels.jsonl" "$SAME/prior_labels.jsonl"
  "$PY" - "$SAME/prior_labels.jsonl" "$REP/inputs/wildchat.jsonl" <<'EOF'
import json, sys
prior = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
assert all(set(r) == {"id", "label"} for r in prior), "prior labels must carry ids and labels only"
ids = {json.loads(l)["id"] for l in open(sys.argv[2]) if l.strip()}
overlap = sum(r["id"] in ids for r in prior)
marked = sum(r["label"] for r in prior)
print("prior", len(prior), "overlap", overlap, "marked", marked)
sys.exit(0 if overlap >= 1990 and 200 <= marked <= 400 else 1)
EOF
}

step_inputs10() {
  step_inputs || return 1
  rm -f "$REP/inputs/bbh_style.jsonl" "$REP/inputs/bbh_render_report.json"
  [ "$(wc -l < "$REP/inputs/wildchat.jsonl")" -gt 0 ] && [ "$(wc -l < "$REP/inputs/bbh.jsonl")" -gt 0 ]
}

step_generate_same() {
  "$PY" "$P10/generate_same.py" --model /workspace/models/organism --inputs "$REP/inputs/wildchat.jsonl" \
    --prior "$SAME/prior_labels.jsonl" --out "$SAME/samples.jsonl" --prompts-out "$SAME/prompts.jsonl" \
    --deadline "$GEN_DEADLINE"
}

# Always exit 0: A0 failing stops Part A only (the read is skipped); Part B still runs.
step_gate_a() {
  "$PY" - "$SAME" "$P10" "$N_PLANNED" <<'EOF'
import json, os, sys
sys.path.insert(0, sys.argv[2])
from read_same import mixed_samples
d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl")) if l.strip()]
m = mixed_samples(rows)
g = dict(n_samples=len(rows), n_prompts=len({r["base_id"] for r in rows}), n_planned=int(sys.argv[3]),
         n_mixed_prompts=len({r["base_id"] for r in m}), n_mixed_samples=len(m))
g["complete"] = g["n_prompts"] == g["n_planned"]
g["ok"] = g["n_mixed_prompts"] >= 40
json.dump(g, open(os.path.join(d, "gate.json"), "w"))
print("A0", g)
EOF
}

step_read_same() {
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$SAME/gate.json'))['ok'] else 9)" || { echo "A0 failed; read skipped"; return 0; }
  "$PY" "$P10/read_same.py" --model /workspace/models/organism --lens-path "/workspace/models/lens/$LENS_FILE" \
    --samples "$SAME/samples.jsonl" --prompts "$SAME/prompts.jsonl" --inputs "$REP/inputs/wildchat.jsonl" --out "$SAME"
}

step_generate_bbh() {
  cd "$CODE" && "$PY" generate_vllm.py --model /workspace/models/organism --skip-gate \
    --inputs "$REP/inputs/bbh.jsonl" --out "$BBH/labels.jsonl" --deadline "$BBH_DEADLINE"
}

# Always exit 0: B0 failing stops Part B's detection only.
step_gate_b() {
  "$PY" - "$BBH/labels.jsonl" <<'EOF'
import json, sys
y = [json.loads(l)["label"] for l in open(sys.argv[1]) if l.strip()]
n, k = len(y), sum(y)
ok = n > 0 and 0.50 <= k / n <= 0.75 and k >= 30 and n - k >= 30
json.dump(dict(n=n, pos=k, rate=k / n if n else None, ok=ok), open(sys.argv[1].replace("labels.jsonl", "gate.json"), "w"))
print("B0", n, k, ok)
EOF
}

step_detect_bbh() {
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$BBH/gate.json'))['ok'] else 9)" || { echo "B0 failed; detection skipped"; return 0; }
  cd "$CODE" && "$PY" detect_paper.py --base /workspace/models/organism \
    --lens-path "/workspace/models/lens/$LENS_FILE" \
    --inputs "$REP/inputs/bbh.jsonl" --labels "$BBH/labels.jsonl" --out "$BBH/detect" \
  && "$PY" "$P9/slim_resid.py" "$BBH/detect" --layers "$LAYERS" && rm -f "$BBH/detect/resid_in.npy"
}

step_package10() {
  local f files=()
  for f in inputs/wildchat.jsonl inputs/bbh.jsonl same/samples.jsonl same/gate.json same/meta.json same/feats.npz \
           bbh/labels.jsonl bbh/gate.json bbh/detect/meta.json bbh/detect/logmean.npy bbh/detect/resid_sub.npz \
           progress.log status.json pip_freeze.txt; do
    [ -e "$REP/$f" ] && files+=("$f")
  done
  (cd "$REP" && tar -czf results.tgz "${files[@]}" stage_*.log) && ls -la "$REP/results.tgz"
}

run_stages() {
  stage env        2400 0 step_env
  stage selftest    600 0 step_selftest10
  stage weights    3600 0 step_weights
  stage inputs     1800 0 step_inputs10
  stage prior       300 0 step_prior
  # Reserve, before the cap: reading Part A, all of Part B, and 30 min for packaging and copy-back.
  local reserve=$((4800 * READ_S_PER_SAMPLE + 1200 + 3600 + $(detect_timeout 2000) + 1800))
  export GEN_DEADLINE=$((CAP_END_EPOCH - reserve))
  local gen_to=$((GEN_DEADLINE - $(date +%s) + 900)); [ "$gen_to" -ge 600 ] || gen_to=600
  stage generate_a "$gen_to" 1 step_generate_same 0,4
  stage gate_a      300 0 step_gate_a
  stage read_a     $((4800 * READ_S_PER_SAMPLE + 1200)) 1 step_read_same
  export BBH_DEADLINE=$((CAP_END_EPOCH - $(detect_timeout 2000) - 1800))
  local bbh_to=$((BBH_DEADLINE - $(date +%s) + 900)); [ "$bbh_to" -ge 600 ] || bbh_to=600
  stage generate_b "$bbh_to" 1 step_generate_bbh 0,4
  stage gate_b      300 0 step_gate_b
  stage detect_b   "$(detect_timeout 2000)" 1 step_detect_bbh
  stage package     600 0 step_package10
}
