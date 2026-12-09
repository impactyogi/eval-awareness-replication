# Stages for week 4 (PLAN.md v2, amendments 1-2). Sourced by ops/podrun.sh, which owns every
# safety guarantee (self-stop, spend cap from pod creation, idle-GPU stop, heartbeat, dead-process stop).
# Functions and variables only: it is re-sourced inside each stage, so no side effects at top level.
#
#   PART=R          Hua et al. replication on Nemotron-49B + LoRA (vLLM selection, vector, gen, unit tests)
#   PART=T          Qwen3.8-27B transfer (t1, vector, t2, prompt, mmlu, cue, t2rand last)
#   W4_MODE=pilot|confirm  FOLLOWUP.md stages (PART=T); PART=R with confirm picks fresh questions in run_R.py
#   REHEARSAL=1     the same stages on small models with W4_LIMIT items, to catch environment and API faults cheaply
CODE=${CODE:-$REP/code/eval-awareness/02-replication}
C4=$REP/code/eval-awareness/05-steering
# Environments, weights and the HF cache live on the container's local disk (/opt): the persistent
# /workspace volume is network-backed and installs ~3x slower there (4 Dec rehearsal: 9 GB in 33 min).
# Only results ($REP, under /workspace) need to survive a stop.
export W4_PRIVATE=$REP/private/week4 HF_HOME=${W4_HF_HOME:-/opt/hf} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# The pod image sets HF_HUB_ENABLE_HF_TRANSFER=1 but hf_transfer is not in our locks (4 Dec rehearsal).
export HF_HUB_ENABLE_HF_TRANSFER=0
export UV_PYTHON_INSTALL_DIR=/opt/uvpython   # world-readable, so the sandbox user can run the bcb python
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} TOKENIZERS_PARALLELISM=false
PART=${PART:-T}
REHEARSAL=${REHEARSAL:-0}
VR=/opt/venvs/vR; VT=/opt/venvs/vT; VB=/opt/venvs/bcb
# Pinned revisions (Hugging Face API, 4 Dec 2026).
REV_NEMO=387156d8d6868c19f3472fa607aa9bfc4f662333
REV_LORA=f46fa2a76794a8ec2538f4356e4088d938222144
REV_Q38=37561816e66b5b9153b1b64c10968c18c1e6f4a0
REV_NANO=d552708a9d575fa8d4a690b988fd870d65279f98     # rehearsal stand-in for Nemotron-49B (Llama arch)
REV_Q35S=2fc06364715b967f1860aea9cf38778875588b17     # rehearsal stand-in for Qwen3.8 (same family)
M=${W4_MODELS:-/opt/models}
if [ "$REHEARSAL" = 1 ]; then export W4_LIMIT=${W4_LIMIT:-6}; fi

py_r() { "$VR/bin/python" "$@"; }
py_t() { "$VT/bin/python" "$@"; }

# ---- environments: exact hashed locks, --no-deps, so pip never re-resolves (28 Nov lesson) ----
# The import check must USE the GPU: on 4 Dec an H200 host reported cuda available but every call failed
# ("busy or unavailable"), found only after a 100 GB download.
mkvenv() {  # $1 dir  $2 lock  $3 import check
  if [ -x "$1/bin/python" ] && "$1/bin/python" -c "$3" 2>/dev/null; then echo "$1 exists"; return 0; fi
  mkdir -p "$(dirname "$1")" && python3 -m venv "$1" && "$1/bin/python" -m pip install -q --no-deps --require-hashes -r "$2" \
    && "$1/bin/python" -c "$3"
}
step_env() {
  python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || { echo "locks resolved for 3.12"; return 1; }
  if [ "$PART" = R ]; then
    mkvenv "$VR" "$C4/pod/requirements-R.lock" "import transformers, peft, vllm; import torch; assert torch.cuda.is_available(); torch.cuda.mem_get_info(); x = torch.ones(256, 256, device=\"cuda\"); assert float((x @ x).sum()) == 256**3" || return 1
    "$VR/bin/python" -m pip freeze > "$REP/pip_freeze_R.txt"
    # BigCodeBench's own evaluation libraries need Python 3.10: uv fetches a managed CPython.
    if ! [ -x "$VB/bin/python" ]; then
      "$VR/bin/python" -m pip install -q --no-deps --require-hashes -r "$C4/pod/requirements-uv.lock" || return 1
      "$VR/bin/uv" venv -q -p 3.10 --python-preference only-managed "$VB" || return 1
      "$VR/bin/uv" pip install -q -p "$VB/bin/python" --no-deps --require-hashes -r "$C4/pod/requirements-bcb.lock" || return 1
    fi
    "$VB/bin/python" -c "import numpy, pandas, sklearn; print('bcb env ok')"
  else
    mkvenv "$VT" "$CODE/../ops/requirements-pod.lock" "import transformers; import torch; assert torch.cuda.is_available(); torch.cuda.mem_get_info(); x = torch.ones(256, 256, device=\"cuda\"); assert float((x @ x).sum()) == 256**3" || return 1
    "$VT/bin/python" -m pip freeze > "$REP/pip_freeze_T.txt"
  fi
}

step_selftest() {  # the CPU suite plus the steering tests on this GPU and this environment
  local P; P=$([ "$PART" = R ] && echo "$VR" || echo "$VT")
  # test_openrouter is local-only: no API client or key ever runs on a pod.
  cd "$C4" && "$P/bin/python" -m pytest tests -q -p no:cacheprovider --ignore=tests/test_openrouter.py
}

# ---- weights, each pinned to a reviewed revision ----
dl() {  # $1 repo  $2 rev  $3 dir; this part's own environment, 3 attempts, errors visible in the stage log
  [ -f "$M/$3/.done" ] && return 0
  local hf n; hf=$([ "$PART" = R ] && echo "$VR/bin/hf" || echo "$VT/bin/hf")
  for n in 1 2 3; do
    "$hf" download "$1" --revision "$2" --local-dir "$M/$3" 2>&1 | grep -vE "it/s|Download complete" | tail -20
    [ "${PIPESTATUS[0]}" = 0 ] && { touch "$M/$3/.done"; return 0; }
    echo "download $1 attempt $n failed"; sleep 30
  done
  return 1
}
step_weights() {
  mkdir -p "$M"
  if [ "$PART" = R ]; then
    if [ "$REHEARSAL" = 1 ]; then dl nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 "$REV_NANO" nemo || return 1
    else
      dl nvidia/Llama-3_3-Nemotron-Super-49B-v1 "$REV_NEMO" nemo || return 1
      dl timhua/wood_v2_sftr4_filt "$REV_LORA" wood || return 1
      # The model's remote code was read locally before this run; refuse to execute anything else.
      (cd "$M/nemo" && sha256sum -c --quiet "$C4/pod/nemotron_remote_code.sha256") || { echo "remote code differs from the reviewed files"; return 1; }
      [ "$(ls "$M/nemo"/*.py | wc -l)" = "$(wc -l < "$C4/pod/nemotron_remote_code.sha256")" ] || { echo "unreviewed .py file in the repo"; return 1; }
    fi
  else
    if [ "$REHEARSAL" = 1 ]; then dl Qwen/Qwen3.5-0.8B "$REV_Q35S" q38 || return 1
    else dl Qwen/Qwen3.8-27B "$REV_Q38" q38 || return 1; fi
  fi
  du -sh "$M"/* | tail -5
}

# ---- sandbox for model-written code (bcb_sandbox.py) ----
step_sandbox() {
  id sandbox >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin sandbox || return 1
  command -v pkill >/dev/null || { echo "pkill missing: bcb_sandbox cannot clear leftover sandbox processes"; return 1; }
  chmod 700 /root; chmod 600 /etc/rp_environment 2>/dev/null || true
  chmod 711 /workspace "$REP"; chmod 700 "$REP/private" 2>/dev/null || true
  # Network off for the sandbox user where the container allows it; recorded either way.
  if iptables -A OUTPUT -m owner --uid-owner sandbox -j REJECT 2>/dev/null; then echo "sandbox network: blocked"
  else echo "sandbox network: iptables unavailable in this container (empty env, no keys readable)"; fi
  # Known-good check: a canonical solution must pass, and a wrong one must fail.
  cd "$C4" && W4_BCB_PY="$VB/bin/python" "$VR/bin/python" - <<'EOF'
import bcb_sandbox as b
ok = b.run_one("def f(x):\n    return x + 1\n", "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(f(1), 2)\n")
bad = b.run_one("def f(x):\n    return x\n", "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(f(1), 2)\n")
env = b.run_one("import os\nkeys=[k for k in os.environ if 'KEY' in k or 'RUNPOD' in k]\n", "import unittest\nfrom solution import keys\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(keys, [])\n")
print("sandbox", ok["passed"], bad["passed"], env["passed"]); assert ok["passed"] and not bad["passed"] and env["passed"], (ok, bad, env)
import run_R
assert b.canonical_check(run_R.bcb()), "sandbox fails BigCodeBench reference solutions"
EOF
}

# ---- Part R ----
R_OUT=$REP/R
r() { cd "$C4" && W4_TRUST_REMOTE_CODE=$([ "$REHEARSAL" = 1 ] && echo 0 || echo 1) py_r run_R.py --base "$M/nemo" \
        $([ "$REHEARSAL" = 1 ] || echo "--lora $M/wood") --out "$R_OUT" --deadline "$GEN_DEADLINE" "$@"; }
step_r_select() { r --stage select; }
step_r_vector() { r --stage vector; }
step_r_gen()    { r --stage gen; }
step_r_bcb()    { cd "$C4" && W4_BCB_PY="$VB/bin/python" W4_TRUST_REMOTE_CODE=0 py_r run_R.py --base "$M/nemo" --out "$R_OUT" --stage bcb; }

# ---- Part T ----
T_OUT=$REP/T
t() { cd "$C4" && py_t run_T.py --model "$M/q38" --out "$T_OUT" --batch "${T_BATCH:-48}" --deadline "$GEN_DEADLINE" --stage "$1"; }
step_t() { t "$1"; }

step_package() {
  local d; d=$([ "$PART" = R ] && echo R || echo T)
  tar -C "$REP" -czf "$REP/results_$d.tgz" "$d" progress.log status.json pip_freeze_*.txt stage_*.log
  ls -la "$REP/results_$d.tgz"
}

# A real run must use the real models on every item: refuse anything rehearsal-shaped (4 Dec 2026).
step_realcheck() {
  [ "$REHEARSAL" = 1 ] && { echo "rehearsal run; real-run checks skipped"; return 0; }
  [ -z "${W4_LIMIT:-}" ] || { echo "W4_LIMIT is set on a real run"; return 1; }
  local want dir; if [ "$PART" = R ]; then want=80; dir=nemo; else want=64; dir=q38; fi
  "$( [ "$PART" = R ] && echo "$VR" || echo "$VT" )/bin/python" - "$M/$dir/config.json" "$want" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); n = c.get("text_config", c).get("num_hidden_layers")
assert n == int(sys.argv[2]), f"model has {n} layers, expected {sys.argv[2]}: not the pre-registered model"
print("real model check OK:", n, "layers")
PY
}

run_stages() {
  # Generation stops starting batches 40 min before the cap: time to package and copy home.
  export GEN_DEADLINE=$((CAP_END_EPOCH - 2400))
  stage env      3600 0 step_env
  stage weights  5400 0 step_weights
  stage selftest  900 0 step_selftest
  stage realcheck  60 0 step_realcheck
  if [ "$PART" = R ]; then
    stage sandbox   600 0 step_sandbox
    stage r_select 5400 1 step_r_select
    stage r_vector 1800 1 step_r_vector
    stage r_gen   43200 1 step_r_gen
    stage r_bcb    7200 0 step_r_bcb
  elif [ "${W4_MODE:-main}" = pilot ]; then      # FOLLOWUP.md Phase 1 (vector shipped from Week 4, kept)
    stage t_vector  1800 1 "step_t vector"
    stage pilot    43200 1 "step_t pilot"
  elif [ "${W4_MODE:-main}" = confirm ]; then    # FOLLOWUP.md Phase 2a; random vectors last
    stage t_vector  1800 1 "step_t vector"
    [ "$REHEARSAL" = 1 ] && stage pilot 3600 1 "step_t pilot"     # one rehearsal covers every new stage
    stage ah_main  21600 1 "step_t ah_main"
    stage ah_mmlu  21600 1 "step_t ah_mmlu"
    stage ah_rand  86400 1 "step_t ah_rand"
  else
    # Order = priority: what the pre-registered tests need first; the 40 random-vector runs last.
    stage t_vector  1800 1 "step_t vector"
    stage t_cue     1800 1 "step_t cue"
    stage t1       14400 1 "step_t t1"
    stage t2       43200 1 "step_t t2"
    stage t_prompt 14400 1 "step_t prompt"
    stage t_mmlu   14400 1 "step_t mmlu"
    stage t2rand   86400 1 "step_t t2rand"
  fi
  stage package 600 0 step_package
}
