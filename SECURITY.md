# Security

This repository reproduces published experiments. Its pod environments pin the exact
package versions the original authors used, which are also the versions each run
installed. Many of those versions now have published advisories, and GitHub's
Dependabot lists them on the Security tab: 356 open alerts on 12 December 2026 and 368
on 23 December 2026, 16 of them critical. **The pins are deliberate and are not updated**,
because changing them would change what was run (reviewed again on 23 December 2026). The
local test environment records no run, so its pins are kept current. Dependabot update PRs are closed, not merged.

## Which files the alerts come from

| File (and its `.lock`) | What it pins | Used for | Open alerts, 12 Dec 2026 |
|---|---|---|---|
| `05-steering/pod/requirements-bcb.txt` | BigCodeBench's eval requirements (`bigcode-project/bigcodebench` @ `09dd993f`) | BigCodeBench sandbox, Part 5 | 238 (12 critical) |
| `05-steering/pod/requirements-R.txt` | Hua et al.'s own pins (`steering-eval-awareness-public` @ `c5fa5120`) | Part 5 steering | 60 (2 critical) |
| `ops/requirements-pod.txt` | The paper's pins plus vLLM | GPU pods, Parts 3-5 | 44 (1 critical) |
| `ops/requirements-tests.txt` | torch for the local tests (raised to 2.16.0 on 23 Dec 2026, except Intel Macs, which have no newer wheels and keep 2.2.2; not a run environment) | Local tests only | 10 (1 critical); cleared except on Intel Macs and advisories with no fixed release |
| `requirements.txt` | Core packages from `ops/requirements-pod.lock` | Reference | 4 |

## Using them safely

- **Install the pod environments only on a rented GPU pod that is used for one run and
  then deleted.** Keep no other data or credentials on it. The one exception is the
  short-lived, pod-only stop key described in [`ops/README.md`](ops/README.md): create it
  for one run and delete it afterwards.
- **Don't reuse these lockfiles for anything else**, especially a service reachable from
  a network or one that handles other people's files. For new work, resolve current
  versions and run `pip-audit` on them.

## Why the runs are contained

The full account, with `pip-audit` results, is in
[`ops/README.md`, "Known vulnerabilities in the pinned environments"](ops/README.md#known-vulnerabilities-in-the-pinned-environments).
In short:

- vLLM runs in offline mode, so its web API server, where most of its advisories lie,
  never starts.
- Models, adapters and lenses are pinned to reviewed commits. Weights load with
  `use_safetensors=True`, adapters holding pickle files are refused, and the lens is
  hash-checked before `torch.load(weights_only=True)`.
- Model-written code runs only in the BigCodeBench sandbox (`05-steering/bcb_sandbox.py`):
  an unprivileged user, an empty environment, resource limits, and its processes killed
  after each task.
- The local tests never load third-party model files.

## Reporting a problem

Please open a GitHub issue. Leave out exploit details, and say that you have a security
report so a private channel can be arranged.
