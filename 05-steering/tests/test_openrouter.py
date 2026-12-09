import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import openrouter as O  # noqa: E402

M = "deepseek/deepseek-v4-pro-0813"
KEY = "sk-or-v1-SECRETSECRET"
MSG = [{"role": "user", "content": "hi"}]


class Resp:
    def __init__(self, code, body):
        self.status_code, self._b, self.text = code, body, json.dumps(body)

    def json(self):
        return self._b


class FakeSession:
    def __init__(self, replies):
        self.replies, self.bodies = list(replies), []

    def post(self, url, headers, data, timeout):
        self.bodies.append(json.loads(data))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def ok(provider="DeepInfra", cost=0.01, content="{}"):
    return Resp(200, dict(provider=provider, choices=[dict(message=dict(content=content), finish_reason="stop")],
                          usage=dict(cost=cost, prompt_tokens=5, completion_tokens=3)))


def client(tmp_path, replies, cap=1.0):
    return O.Client(cap, session=FakeSession(replies), key=KEY, ledger=tmp_path / "ledger.jsonl",
                    zdr_index={M: {"DeepInfra"}}, prices={M: (1e-6, 4e-6)})


def test_request_asks_for_zdr_and_records_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(O.time, "sleep", lambda s: None)
    c = client(tmp_path, [ok()])
    r = c.chat(M, MSG, 100)
    body = c.s.bodies[0]
    assert body["provider"]["zdr"] is True and body["provider"]["data_collection"] == "deny"
    assert body["provider"]["only"] == ["deepinfra/fp8"] and body["provider"]["allow_fallbacks"] is False
    assert body["reasoning"] == {"enabled": True} and body["seed"] == 0
    assert r["zdr_ok"] and r["cost"] == 0.01 and abs(c.spent - 0.01) < 1e-12
    assert KEY not in (tmp_path / "ledger.jsonl").read_text()


def test_unpinned_model_refused(tmp_path):
    with pytest.raises(ValueError):
        client(tmp_path, []).chat("openai/gpt-9", MSG, 10)


def test_other_zdr_provider_stops(tmp_path):
    c = O.Client(1.0, session=FakeSession([ok(provider="Wafer")]), key=KEY, ledger=tmp_path / "l.jsonl",
                 zdr_index={M: {"DeepInfra", "Wafer"}}, prices={M: (1e-6, 4e-6)})
    with pytest.raises(O.ProviderMismatch):
        c.chat(M, MSG, 10)


def test_non_zdr_provider_stops(tmp_path):
    with pytest.raises(O.PrivacyViolation):
        client(tmp_path, [ok(provider="SomeoneElse")]).chat(M, MSG, 10)


def test_cap_refuses_before_calling(tmp_path):
    c = client(tmp_path, [], cap=0.0001)
    with pytest.raises(O.CapReached):
        c.chat(M, MSG, 100)
    assert c.s.bodies == []


def test_cap_counts_earlier_runs(tmp_path):
    (tmp_path / "ledger.jsonl").write_text(json.dumps(dict(cost=0.9995)) + "\n")
    with pytest.raises(O.CapReached):
        client(tmp_path, [ok()]).chat(M, MSG, 1000)


def test_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(O.time, "sleep", lambda s: None)
    c = client(tmp_path, [Resp(429, {}), ConnectionError("boom " + KEY), Resp(502, {}), ok()])
    assert c.chat(M, MSG, 10)["error"] is None


def test_error_text_is_scrubbed(tmp_path):
    c = client(tmp_path, [Resp(401, dict(msg="bad key " + KEY))])
    r = c.chat(M, MSG, 10)
    assert KEY not in r["error"] and "[KEY]" in r["error"]


def test_cap_must_stay_within_limit():
    with pytest.raises(ValueError):
        O.Client(500, session=FakeSession([]), key=KEY, zdr_index={}, prices={})
