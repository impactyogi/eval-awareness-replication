#!/usr/bin/env bash
# preflight_local.sh: everything that can fail without a GPU fails here, for free.
# ops/launch.sh runs it first and ships nothing unless it passes.
#
#   bash ops/preflight_local.sh
#
#   1. Shell syntax of every pod script, including each phase's stages.sh.
#   2. The pod environment resolves: requirements-pod.txt + overrides-pod.txt, constrained to the
#      paper's own lockfile (constraints-paper.txt) and to packages released by 2026-10-08, resolved for
#      linux x86_64 / Python 3.12 (the pod) must equal the committed requirements-pod.lock.
#      28 Nov 2026: a resolver conflict killed the run in minute 1 on a rented A100.
#   3. Every phase's tests and the safety layer (ops/tests/test_ops.py drives
#      podrun.sh with fake runpodctl/nvidia-smi through failure, timeout, cap, idle GPU,
#      killed process and the empty-file shipping bug).
set -euo pipefail
cd "$(dirname "$0")"
fail() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }

echo "== 1. shell syntax"
for f in ./*.sh ../[0-9][0-9]-*/stages.sh rehearsal/*.sh; do bash -n "$f" || fail "syntax: $f"; done

echo "== 2. pod environment resolves and matches the lock"
T=$(mktemp); trap 'rm -rf "$T" "$T.venv"' EXIT
uv pip compile requirements-pod.txt --override overrides-pod.txt -c constraints-paper.txt --exclude-newer 2026-10-08 \
   --python-platform x86_64-manylinux_2_28 --python-version 3.12 --generate-hashes --no-header -q -o "$T" \
   || fail "requirements-pod.txt does not resolve for the pod (see uv output above)"
# Compare pins AND hashes (every non-comment line), so a changed artifact is caught too.
diff <(grep -v -E '^ *#' "$T") <(grep -v -E '^ *#' requirements-pod.lock) >/dev/null \
   || fail "requirements-pod.lock is stale: regenerate it with the command in its header"
grep -q '^vllm==0.19.0 ' requirements-pod.lock || fail "lock lost the vllm pin"
python3 - requirements-pod.lock <<'PY' || fail "lock has a pin without a --hash (pod installs with --require-hashes)"
import re, sys
blocks = re.split(r"\n(?=[A-Za-z0-9])", open(sys.argv[1]).read())
bad = [b.split()[0] for b in blocks if re.match(r"[A-Za-z0-9]", b) and "--hash=sha256:" not in b]
if bad:
    print("no hash:", bad)
    sys.exit(1)
PY

echo "== 3. tests"
# Hashed test env (system python lacks torch). Regenerate requirements-tests.lock with its header command.
uv venv -q --clear --python 3.12 "$T.venv" && uv pip install -q --python "$T.venv/bin/python" --require-hashes -r requirements-tests.lock || fail "test env"
(cd .. && "$T.venv/bin/python" -m pytest shared/tests [0-9][0-9]-*/tests baseline-check/tests corrections/tests ops/tests -q -p no:cacheprovider) || fail "tests"
echo "PREFLIGHT OK"
