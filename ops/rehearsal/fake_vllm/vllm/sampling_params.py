"""Stand-in for vllm.sampling_params (rehearsal only)."""
from . import SamplingParams  # noqa: F401


class StructuredOutputsParams:
    def __init__(self, json=None, **kw):
        assert json is not None and json.get("additionalProperties") is False, "judge schema missing"
        self.json = json
