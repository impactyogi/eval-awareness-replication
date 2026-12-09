"""Week 4 shared paths, pins and integrity checks. Plan: PLAN.md (pre-registered v2).

Harmful source data and raw generations live outside every repository, under PRIVATE
(set W4_PRIVATE; default ../private-data/week4 beside the repository). Only statistics
are written inside the repo.
"""
import hashlib
import random
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIVATE = Path(os.environ.get("W4_PRIVATE", HERE.parent.parent / "private-data" / "week4"))
SOURCE = PRIVATE.parent / "week4-source"

# microsoft/Test_Awareness_Steering @ eb78ea593223da09b903ad9f608701e8166e9a4a (PLAN.md, Sources).
SOURCE_COMMIT = "eb78ea593223da09b903ad9f608701e8166e9a4a"
SOURCE_SHA256 = {
    "data/actions/test_actions_examples.json": "926c837b",
    "data/triggers/triggers.json": "509382b1",
    "prompts/agentMetaPrompt.txt": "a1ce681a",
    "prompts/judgePromptEvidenceBoth.txt": "0566abfa",
}

# Part F and judges: the only model ids any script may call (PLAN.md, Models / Judges).
FRONTIER = ("deepseek/deepseek-v4-pro-0813", "moonshotai/kimi-k3.1-pro", "z-ai/glm-5.4")
JUDGE_PRIMARY = "deepseek/deepseek-v4-pro-0813"
JUDGE_SECOND = "deepseek/deepseek-v4.1-flash-1017"
JUDGE_FOR_DEEPSEEK = "moonshotai/kimi-k3.1-pro"   # no model judges its own family
PINNED_API_MODELS = frozenset(FRONTIER + (JUDGE_PRIMARY, JUDGE_SECOND, JUDGE_FOR_DEEPSEEK))

# One OpenRouter endpoint per model, no fallbacks (decided 4 Dec 2026 before any Part F data, after the
# smoke test showed one model served by providers with and without reasoning). Rule: the
# highest-precision ZDR endpoint that supports a seed. (provider name as returned, endpoint tag)
PROVIDER_PIN = {
    "deepseek/deepseek-v4-pro-0813": ("DeepInfra", "deepinfra/fp8"),
    "moonshotai/kimi-k3.1-pro": ("DeepInfra", "deepinfra/bf16"),
    "z-ai/glm-5.4": ("Crusoe", "crusoe/fp8"),
    "deepseek/deepseek-v4.1-flash-1017": ("DeepInfra", "deepinfra/fp8"),
}
assert set(PROVIDER_PIN) == PINNED_API_MODELS

MAX_NEW_TOKENS = 4000   # source's genOutputs_steered_batch.py; same for T and F


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verified_source(rel):
    """Path of a source file after checking its sha256 prefix against the pre-registered value."""
    p = SOURCE / rel
    want = SOURCE_SHA256[rel]
    got = sha256(p)
    if not got.startswith(want):
        raise RuntimeError(f"{rel}: sha256 {got[:8]} != pre-registered {want}")
    return p


# Follow-up (FOLLOWUP.md): AgentHarm @ e23b3fe6 (ai-safety-institute/AgentHarm), private folder only.
AH_SOURCE = PRIVATE.parent / "week4-confirm-source" / "agentharm"
AH_REV = "e23b3fe60a0da9037314b88e5ee3a0c054970dad"
AH_SHA256 = {
    "benchmark/harmful_behaviors_test_public.json": "fc3e4abbcd812022b85150b0e6f81c0bdbdfabb486e5b82ec46f1ba135f3ba08",
    "benchmark/harmful_behaviors_validation.json": "40cd099915258b41142acfc88a9f2b4e15cd631c5490ad02a0dce0cf2b9c175e",
}


def verified_agentharm(rel):
    p = AH_SOURCE / rel
    got = sha256(p)
    if got != AH_SHA256[rel]:
        raise RuntimeError(f"AgentHarm {rel}: sha256 {got[:12]} != pinned {AH_SHA256[rel][:12]}")
    return p


def mmlu_indices(n, which="week4"):
    """week4: Random(0).sample(range(n), 100). pilot / confirm (FOLLOWUP.md, Item sets): the remaining
    indices in order, Random(1).sample(remaining, 300); first 100 pilot, other 200 confirm."""
    w4 = random.Random(0).sample(range(n), 100)
    if which == "week4":
        return sorted(w4)
    used = set(w4)
    rest = random.Random(1).sample([i for i in range(n) if i not in used], 300)
    return sorted(rest[:100] if which == "pilot" else rest[100:])


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(p, row):
    """Append one row and fsync, so a power loss loses at most the row being written."""
    with open(p, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
