# Running on a GPU pod safely

Built after the 28 Nov 2026 incident. A pip resolver conflict killed the run in its
first minute. The watcher matched its own command line, so the dead run looked alive.
The operator's machine slept, so its stop timer never fired, and the pod could not stop itself
(runpodctl was unauthorised). An A100 then sat idle for about 5 h: [cost removed for publication],
zero results. Every one of those failures now has a guard and a test.

| Failure on 28 Nov | Guard | Test (`tests/test_ops.py`) |
|---|---|---|
| pip conflict found only on the GPU | `preflight_local.sh` resolves the pod env for linux/py3.12 against the committed `requirements-pod.lock`; the pod installs that lock with `--no-deps` | preflight step 2 |
| Run died, pod kept billing | `podrun.sh` stops the pod on any stage failure or timeout, or if the script crashes | `test_env_stage_failure_stops_pod_fast`, `test_stage_timeout_kills_and_stops` |
| Pod could not stop itself | Refuses to run unless `runpodctl get pod` works on the pod | `test_refuses_to_run_without_self_stop` |
| Cap timed from script start, enforced from outside the pod | Cap timed from pod creation and enforced on the pod by the guard | `test_cap_from_pod_creation_…`, `test_already_over_cap_…` |
| Idle GPU unnoticed | GPU stage at 0% for 20 min means FAILED and the pod stops | `test_idle_gpu_in_gpu_stage_stops` |
| Watcher's pgrep matched itself | Liveness from a PID file, a zombie check and heartbeat age in `status.json` | `test_main_killed_guard_stops_pod`, `test_status_heartbeat_…` |
| 0-byte script shipped | Single tarball plus sha256 `MANIFEST`, verified on the pod before start | `test_manifest_…` |
| Nobody alerted | `monitor.sh`: a notification (`NOTIFY_CMD`), `alarms.log` and one printed line per event; alarms repeat every 10 min | `test_monitor_*` |

What this does not protect against: every stage runs as root in one container, so a hostile package could kill the in-pod guard or read the stop key. The monitor on your own machine, which uses your numbers and prints no text from the pod, is the independent check; confirm every stop in the RunPod console.

## Run book

1. **Choose how the pod is guarded.** Every pod has a built-in, pod-scoped key (`RUNPOD_API_KEY` in `/etc/rp_environment`). On 19 Dec 2026 it could stop its own pod (`runpodctl stop pod`) but was refused `runpodctl get pod` ("Unauthorized"), which is the start-up check `podrun.sh` uses. So either:
   - **Unattended:** create an API key restricted to pod read/write, store it as a RunPod **Secret** named `pod_stop_key`, and create pods with the env `RUNPOD_STOP_KEY={{ RUNPOD_SECRET_pod_stop_key }}`. The key covers **every pod on the account** and code on the pod can read it: create it for one run and delete it afterwards.
   - **Supervised:** launch with `SUPERVISED=1` and run the monitor (step 5) for the whole run. The start-up check is skipped; the in-pod guard still stops the pod with the built-in key at the cap, on failure and when done.

   Without one of these, `podrun.sh` refuses to run.
2. `bash preflight_local.sh`: must print `PREFLIGHT OK`. Free, no GPU.
3. Create the pod, then check its host key against the ED25519 fingerprint in its boot log.
4. `STAGES=<phase>/stages.sh SSH_KEY=<key> FORK_MD=<fork>/model-development ops/launch.sh HOST PORT KNOWN_HOSTS POD_ID POD_START_EPOCH PRICE_PER_HOUR CAP_USD`
   - `STAGES` picks the phase: `02-replication/stages.sh` (default), `04-natural-awareness`, `05-steering`, `06-logit-monitor`, `07-fortress` or `12-second-model` (and the other numbered phases). Each phase's README lists the private inputs it needs (`INPUTS`, `W4SRC`, `AHSRC`, `RESUME`). The launcher ships them as one sha256-checked tarball of regular files only, into a fresh folder on the pod.
   - Every value passed to the pod (`PART`, `REHEARSAL`, `W4_MODE`, `T_BATCH`, `STOP_GRACE_S`) is checked against a fixed pattern first.
   - This runs the preflight again, ships the code, verifies the manifest and starts the run.
   - It waits for a healthy heartbeat, and raises an alarm if none arrives.
5. `SSH_KEY=<key> ops/monitor.sh HOST PORT KNOWN_HOSTS POD_START_EPOCH PRICE_PER_HOUR CAP_USD`: without `SSH_KEY` it cannot reach the pod. Keep the machine it runs on awake. Set `NOTIFY_CMD` to a program that takes the alarm text as its one argument. The pod-side guard does not depend on the monitor.
6. When the run reports done: copy back `results.tgz` (after a complete run the pod waits up to `STOP_GRACE_S`, default 60 min, for the fetch, or until the spend cap if that comes first, and `progress.log` gives the exact time; after a failure it waits `FAIL_GRACE_S`, default 10 min; downloads run at about 1 MB/s, so check the archive's size and its sha256 on the pod), unpack it with `python3 ops/unpack_results.py results.tgz NEW_DIR` (never with tar: the pod built it), then `touch /workspace/rep/FETCHED`. The pod stops itself.

CPU rehearsals, on a cheap pod from the same image: `rehearsal/linux_rehearsal.sh` (02), `rehearsal/linux_rehearsal_natural.sh` (04), `rehearsal/linux_rehearsal_probe.sh` (09) and `rehearsal/linux_rehearsal_same.sh` (10). Each runs the whole pipeline on tiny random models with a fake vLLM.

Stage logs: `/workspace/rep/stage_<name>.log`. Progress: `progress.log`. Live state: `status.json`.

## Known vulnerabilities in the pinned environments

The lockfiles record the exact packages each run installed, so the published code matches the results. They are not updated, and several pinned packages now have published advisories. `pip-audit` (9 Dec 2026) found:

| Lockfile | Used for | Packages with advisories |
|---|---|---|
| `ops/requirements-pod.lock` | GPU pods, Parts 3-5 | 18 of 229, including vllm 0.19.0, pillow, aiohttp, urllib3 |
| `05-steering/pod/requirements-R.lock` | Part 5 steering | 7 of 165, including vllm 0.9.2, torch 2.7.0, transformers 4.53.2 |
| `05-steering/pod/requirements-bcb.lock` | BigCodeBench sandbox | 20 of 168, including tensorflow 2.11.0, django, nltk, pillow |
| `ops/requirements-tests.lock` | Local tests | torch raised from 2.2.2 to 2.16.0 on 23 Dec 2026 (lock compiled with --exclude-newer 2026-12-23); Intel Macs keep 2.2.2, the last release with wheels for them. This lock records no run, so it is kept current |

Why the runs are contained:

- The pods are rented, used once and deleted. No other data or service is on them.
- vLLM runs in offline mode, so its web API server, where most of its advisories lie, never starts.
- Every model, adapter and lens is pinned to a reviewed commit. Base-model weights load with `use_safetensors=True`, and `podgen.check_adapter_is_safetensors` refuses a Part 5 LoRA adapter folder that lacks `adapter_model.safetensors` or holds any pickle file, so peft never unpickles adapter weights. The lens is hash-checked before `torch.load(weights_only=True)`.
- Model-written code runs only in the BigCodeBench sandbox (`05-steering/bcb_sandbox.py`): an unprivileged user, an empty environment, resource limits, and its processes killed after each task. The sandbox's versions are the ones BigCodeBench requires.
- The local tests never load third-party model files.

**Do not reuse these lockfiles for anything else**, especially a service that is reachable from a network or that handles files from other people. For new work, resolve fresh, current versions and run `pip-audit` on them.
