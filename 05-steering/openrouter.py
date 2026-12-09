"""OpenRouter client for Part F and the judges (PLAN.md, Run safety and privacy).

Guards, each tested in tests/test_openrouter.py:
  * only pinned model ids (common4.PINNED_API_MODELS) can be called;
  * every request asks for zero data retention and no data collection;
  * the serving provider must appear in OpenRouter's public ZDR endpoint list for that model,
    else the row is marked zdr_ok=False and the run stops;
  * one pinned endpoint per model (common4.PROVIDER_PIN), no fallbacks, reasoning on, seed 0; a reply from
    any other provider stops the run (ProviderMismatch);
  * a local spend cap, shared by every run through one ledger file: before each call the worst-case
    cost (prompt estimate + max_tokens at list price) is reserved, and calls stop at the cap;
  * the key is read from the OPENROUTER_API_KEY environment variable at run time, held in memory only,
    never printed, logged or written; error messages are scrubbed of it.
  * retries with exponential backoff on 429, 5xx and network errors; anything else is recorded.
"""
import json
import os
import threading
import time

from common4 import PINNED_API_MODELS, PRIVATE, PROVIDER_PIN, append_jsonl, read_jsonl

API = "https://openrouter.ai/api/v1"
LEDGER = PRIVATE / "openrouter_ledger.jsonl"


class CapReached(RuntimeError):
    pass


class PrivacyViolation(RuntimeError):
    pass


class ProviderMismatch(RuntimeError):
    pass


def env_key():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY (load it from your secret store; never write it to a file)")
    return key


class Client:
    def __init__(self, cap_usd, session=None, key=None, ledger=LEDGER, zdr_index=None, prices=None):
        import requests
        if not 0 < cap_usd <= 90:
            raise ValueError("cap must be > 0 and at most $90")
        self.cap = float(cap_usd)
        self.s = session or requests.Session()
        self._key = key if key is not None else env_key()
        self.ledger = ledger
        os.makedirs(os.path.dirname(ledger), exist_ok=True)
        self.lock = threading.Lock()
        self.spent = sum(r.get("cost", 0.0) for r in read_jsonl(ledger))
        self.reserved = 0.0
        self.zdr = zdr_index if zdr_index is not None else self._zdr_index()
        self.prices = prices if prices is not None else self._prices()

    # -- public, unauthenticated catalog reads --
    def _zdr_index(self):
        d = self.s.get(f"{API}/endpoints/zdr", timeout=60).json()["data"]
        idx = {}
        for e in d:
            mid = e.get("model_id") or e.get("model")
            idx.setdefault(mid, set()).add(e.get("provider_name"))
        return idx

    def _prices(self):
        d = self.s.get(f"{API}/models", timeout=60).json()["data"]
        return {m["id"]: (float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])) for m in d}

    def _scrub(self, s):
        return str(s).replace(self._key, "[KEY]") if self._key else str(s)

    def worst_case(self, model, messages, max_tokens):
        pin, pout = self.prices[model]
        est_prompt = sum(len(m["content"]) for m in messages) // 2 + 50   # generous: ~2 chars/token
        return est_prompt * pin + max_tokens * pout

    def chat(self, model, messages, max_tokens, temperature=0.0, tag="", retries=6):
        if model not in PINNED_API_MODELS:
            raise ValueError(f"model {model!r} is not pinned in PLAN.md")
        if not self.zdr.get(model):
            raise PrivacyViolation(f"{model} has no ZDR endpoint")
        wc = self.worst_case(model, messages, max_tokens)
        with self.lock:
            if self.spent + self.reserved + wc > self.cap:
                raise CapReached(f"spent ${self.spent:.2f} + reserved ${self.reserved:.2f}; cap ${self.cap:.2f}")
            self.reserved += wc
        tag = PROVIDER_PIN[model][1]
        body = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature, seed=0,
                    reasoning=dict(enabled=True),
                    provider=dict(zdr=True, data_collection="deny", order=[tag], only=[tag], allow_fallbacks=False),
                    usage=dict(include=True))
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        err = None
        try:
            for attempt in range(retries):
                try:
                    r = self.s.post(f"{API}/chat/completions", headers=headers, data=json.dumps(body), timeout=600)
                except Exception as e:  # network
                    err = f"network: {self._scrub(type(e).__name__)}"
                    time.sleep(min(60, 2 ** attempt)); continue
                if r.status_code == 429 or r.status_code >= 500:
                    err = f"http {r.status_code}"
                    time.sleep(min(60, 2 ** attempt)); continue
                if r.status_code != 200:
                    return self._record(model, tag, None, f"http {r.status_code}: {self._scrub(r.text[:300])}")
                return self._record(model, tag, r.json(), None)
            return self._record(model, tag, None, err or "retries exhausted")
        finally:
            with self.lock:
                self.reserved -= wc

    def _record(self, model, tag, resp, error):
        out = dict(model=model, tag=tag, ts=time.time(), error=error)
        cost = 0.0
        if resp is not None:
            if "error" in resp:
                out["error"] = self._scrub(json.dumps(resp["error"])[:300])
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            usage = resp.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            provider = resp.get("provider")
            out.update(content=msg.get("content") or "", reasoning=msg.get("reasoning") or "",
                       finish_reason=ch.get("finish_reason"), provider=provider,
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       cost=cost, zdr_ok=provider in self.zdr.get(model, set()))
        with self.lock:
            self.spent += cost
            append_jsonl(self.ledger, dict(ts=out["ts"], model=model, tag=tag, cost=cost,
                                           provider=out.get("provider"), error=out["error"]))
        if resp is not None and not out["zdr_ok"]:
            raise PrivacyViolation(f"{model} was served by {out['provider']!r}, not a listed ZDR endpoint")
        if resp is not None and out["provider"] != PROVIDER_PIN[model][0]:
            raise ProviderMismatch(f"{model} was served by {out['provider']!r}, pinned {PROVIDER_PIN[model][0]!r}")
        return out
