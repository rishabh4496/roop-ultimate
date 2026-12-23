# P8A — Device fingerprint, provider admission and pinned profiles

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8a-hardware`, 2026-12-23). `P8A.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| A provider was trusted because it was listed and a one-operator session could be created; nothing was run or compared | high | `roop/device_profile.py:verify_route` |
| `auto` on a PC without NVIDIA always chose the CPU, even with working DirectML or ROCm | high | first of them that passes the check |
| `coreml`, asked for by name, always ran on the CPU | medium | same check |
| `--cuda_device_id N` was applied after settings and memory limits were taken from card 0 | medium | `gpu_identity.pin_chosen_card`, before CUDA loads |
| A DirectML, ROCm or CoreML session that silently came up on the CPU was not noticed | medium | `predictor._is_gpu_name` covers them |
| `hardware_key.py` held a second, unused decision maker | low | deleted; `canonical_provider_decision` is the only one |

## How admission works

`verify_route` builds a small convolution network on the provider, runs it, reads from ONNX Runtime's profile where each
operator ran, and compares the result with the CPU (tolerance 1e-2). All four must hold. A failure gets one more try.

- **Stored:** passes only, in `models/runtime_profiles/device_checks.json`, keyed by GPU UUID, compute capability, VRAM,
  driver, ORT, TensorRT, CUDA, cuDNN, torch and Python versions. Free memory, RAM and CPU affinity are not in the key.
- **Not stored:** a pass on a card without a stable ID, or with an unreadable driver version. Those are checked at each start.
- **Shown:** `/api/system/hardware` returns `device_profile` (requested, admitted, active, reason, proof, unknown fields,
  free memory). The System screen has a row per checked provider. The GPU's UUID appears only inside a digest.
- **Recorded:** each render checkpoint stores the profile digest. Resume does not compare it, so a driver update does not
  block an unfinished render.
- **Untouched:** look, model, precision and performance settings. No network access at start.

## Checks

| Check | Result |
|---|---|
| Packet's hardware and provider tests, plus startup and policy tests | 267 passed, 0 failed (25 GPU-marked tests not selected) |
| Full non-GPU backend suite, 28 parallel parts | 10,274 passed, 16 failed; see below |
| V2 lint, typecheck, generated types, render checks, build, offline check; V1 typecheck | all pass |
| Browser tests on the demo engine | 172 passed, 0 failed |
| RTX 4070, first start | TensorRT active, 2 of 2 operations on it, 1.3e-4 from the CPU; CUDA 10 of 10, 1.2e-7 |
| RTX 4070, later start | pass reused, same digest; also seen in the running app on the System screen |
| Independent review (one Haiku agent, not the author) | no high finding; 2 medium and 1 low fixed; its cuDNN question fixed |

The counts cover two runs of the five-operation network: CUDA runs five each time; TensorRT fuses them into one.

**The 16 suite failures.** One was a test that allowed a DirectML request to end quietly on the CPU; it now demands the
error. One was a race in `test_zero_copy_buffer_pool.py` itself (its source was built on another CUDA stream; both real
callers build it on the slot's own); the test now waits. The other 14, in five files, need another test process beside
them: 12 met the shared update or render lock, one a Windows temporary folder, and one ended with exit code 2 under load.
Those five files pass when run apart from the updater's tests (203 passed). The checkpoint field was added while the
suite ran; every test file that names the checkpoint or render-plan code was run afterwards (531 passed).

## Limits

- `UNVERIFIED`: RTX 3060 Laptop, several GPUs, AMD, DirectML, CoreML, and a real driver update. Their rules are tested
  with a stand-in ONNX Runtime only.
- The check proves the provider, not each model. Precision per model stays with `precision_policy` and `aux_canary`.
- The packet asks for a signed profile. This one has a SHA-256 digest, not a signature.
- TensorRT's engine cache is separated by GPU name, compute capability and driver, not UUID, so two identical cards share
  it. Changing that would discard about 27 minutes of built engines.
- The decision holds until the app closes. A GPU that fails both tries at start is not used until a restart.
- Two app processes that write the store at once can lose one entry; the cost is one more check.
- Codec support and the PCI address are listed as unknown in the profile.

## Rollback

Revert the commit. `device_checks.json` is then ignored and can be deleted.
