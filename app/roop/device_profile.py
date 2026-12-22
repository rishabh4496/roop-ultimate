"""What this device is, and which execution providers were proven to work on it (P8A).

`onnxruntime` lists a provider when its DLL is present, and a session keeps listing it even when it runs nothing on
it. So a provider is admitted by `backend_manager.canonical_provider_decision` only after `verify_route` built a small
network on it, ran it, saw every operator execute there, and got the CPU's numbers back.

The first TensorRT check took 3-17 s on the RTX 4070, so a PASS is remembered for this exact card, driver and library
set. A failure is never remembered: it may have been a busy GPU.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import threading
from collections import Counter
from dataclasses import replace

from roop import hardware_key as hk
from roop.degrade import swallowed as _swallowed

# X[1,1,16,16] -> Conv -> Relu -> Conv -> Sigmoid -> Add(X) -> Y, opset 13. Conv makes it load cuDNN, which the
# one-Relu graph in trt_probe.py does not.
_PROBE = base64.b64decode(
    "CAgSADrqAgoiCgFYCgFhEgFjIgRDb252KhEKBHBhZHNAAUABQAFAAaABBwoMCgFjEgFyIgRSZWx1CiIKAXIKAWISAWQiBENvbnYqEQoEcGFkc0"
    "ABQAFAAUABoAEHCg8KAWQSAXMiB1NpZ21vaWQKDgoBcwoBWBIBWSIDQWRkEgVwcm9iZSpXCAIIAQgDCAMQAUIBYUpI/tRYvylcDz9t5/u9L93k"
    "Pmq8dD8tsp09bxIDO9EiW79WDu2+AAAAgMdLtz5aZBs/RrZzvj81Xr+HFtm+/KlRPyGwEr+mm8S9KlcIAQgCCAMIAxABQgFiSkgIrFw/MzNzv/"
    "LSTT5mZmY/5/sJv/Cnxj1zaFE/bec7vxKDQD2JQQA/Vg6tPm8Sg709Che/vHSTvFyPgr7sUTi9TDeJvlYOLT9aGwoBWBIWChQIARIQCgIIAQoC"
    "CAEKAggQCgIIEGIbCgFZEhYKFAgBEhAKAggBCgIIAQoCCBAKAggQQgQKABAN")
_SHAPE = (1, 1, 16, 16)
_TOLERANCE = 1e-2        # healthy TensorRT is 1.5e-4 from the CPU; outputs span about -1..2
_POLICY = "device-check-1"

_lock = threading.RLock()
_results: dict = {}


class _NotProven(Exception):
    pass


def forget_checks() -> None:
    """Drop this process's answers. The stored passes stay."""
    with _lock:
        _results.clear()


@functools.lru_cache(maxsize=None)
def _ffmpeg_build():
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10, check=True).stdout
        return out.splitlines()[0].strip() or None
    except Exception as error:
        _swallowed("roop/device_profile.py:ffmpeg", error, "FFmpeg build reported as unknown")
        return None


@functools.lru_cache(maxsize=None)
def keys(device_id: int = 0):
    """``(HardwareKey, SoftwareKey)`` of this process's device. What cannot be read stays None."""
    gpu, runtime, driver = {}, {"python": platform.python_version()}, None
    try:
        import torch
        runtime["torch"] = str(torch.__version__)
        if torch.cuda.is_available() and 0 <= device_id < torch.cuda.device_count():
            from roop.backend_manager import _driver_from_smi
            props = torch.cuda.get_device_properties(device_id)
            uuid = str(getattr(props, "uuid", "") or "")
            driver = _driver_from_smi(device_id) or None
            runtime["cuda"] = str(torch.version.cuda)
            runtime["cudnn"] = str(torch.backends.cudnn.version())
            gpu = {"gpu_backend": "cuda" if torch.version.cuda else "rocm",
                   "gpu_uuid": (uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid) if uuid else None,
                   "sm": "%d.%d" % torch.cuda.get_device_capability(device_id),
                   "dedicated_bytes": int(props.total_memory),
                   "integrated": bool(getattr(props, "is_integrated", False))}
    except Exception as error:
        _swallowed("roop/device_profile.py:gpu", error, "GPU identity reported as unknown")
    for name in ("onnxruntime", "tensorrt"):
        try:
            runtime[name] = str(__import__(name).__version__)
        except Exception as error:
            _swallowed("roop/device_profile.py:" + name, error, "library absent or unreadable", strict=False)
    quota = ram = None
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30) * 2 ** 30      # firmware moves the exact figure
        quota = len(psutil.Process().cpu_affinity())
    except Exception as error:
        _swallowed("roop/device_profile.py:host", error, "CPU quota or memory reported as unknown", strict=False)
    from roop.runtime_optimizer import _cpu_simd_capabilities
    hardware = hk.HardwareKey(os=os.name, platform=platform.system().lower(), arch=platform.machine().lower(),
                              cpu_isa=",".join(_cpu_simd_capabilities()) or None, cpu_quota=quota,
                              host_ram_bytes=ram, **gpu)
    return hardware, hk.SoftwareKey(driver=driver, runtime=runtime, ffmpeg_build=_ffmpeg_build(), app_schema=1)


def _run_check(provider: str, device_id: int) -> dict:
    """Build, run and compare the probe on `provider`. Never raises."""
    steps = dict.fromkeys(hk.PROBE_STEPS, False)
    result = {"ok": False, "steps": steps, "ops_on_provider": 0, "ops_total": 0, "max_error": None, "reason": ""}
    try:
        import numpy as np
        import onnxruntime as ort
        image = (np.arange(256, dtype=np.float32) / 128 - 1).reshape(_SHAPE)
        expected = ort.InferenceSession(_PROBE, providers=["CPUExecutionProvider"]).run(None, {"X": image})[0]
        chain = [provider, "CPUExecutionProvider"]
        if provider == "TensorrtExecutionProvider":
            chain.insert(1, "CUDAExecutionProvider")
        chain = [(name, {"device_id": device_id}) if name.startswith(("Tensorrt", "CUDA", "ROCM")) else name
                 for name in chain]
        with tempfile.TemporaryDirectory(prefix="roop_probe_", ignore_cleanup_errors=True) as folder:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.enable_profiling = True
            options.profile_file_prefix = os.path.join(folder, "probe")
            session = ort.InferenceSession(_PROBE, sess_options=options, providers=chain)
            steps["created"] = session.get_providers()[0] == provider
            session.run(None, {"X": image})
            steps["warmed"] = True
            output = session.run(None, {"X": image})[0]
            with open(session.end_profiling(), encoding="utf-8") as handle:
                events = json.load(handle)
        ran = Counter(e["args"].get("provider") for e in events
                      if e.get("cat") == "Node" and str(e.get("name", "")).endswith("_kernel_time")
                      and not str(e["args"].get("op_name", "")).startswith("Memcpy"))
        result["ops_on_provider"], result["ops_total"] = ran[provider], sum(ran.values())
        steps["operators_on_provider"] = 0 < ran[provider] == result["ops_total"]
        error = float(np.abs(output - expected).max())
        if np.isfinite(error):
            result["max_error"] = error
            steps["numerically_verified"] = error <= _TOLERANCE
    except Exception as error:
        _swallowed("roop/device_profile.py:check", error, "provider not admitted")
        result["reason"] = f"{type(error).__name__}: {error}"[:300]
    failed = [name for name, passed in steps.items() if not passed]
    result["ok"] = not failed
    if failed and not result["reason"]:
        result["reason"] = f"{provider} was listed but failed its check on this device: " + ", ".join(failed)
    return result


def verify_route(provider: str, device_id: int = 0) -> dict:
    """Whether `provider` really works here: ``{ok, reason, steps, ops_*, max_error, remembered}``."""
    with _lock:
        if (provider, device_id) in _results:
            return dict(_results[provider, device_id])
        ran = []

        def check():
            print(f"[Provider] Checking {provider} on this device (once per GPU, driver and library version)...",
                  flush=True)
            ran.append(_run_check(provider, device_id))
            if not ran[-1]["ok"]:       # the GPU may only have been busy, and this answer lasts until the app closes
                ran.append(_run_check(provider, device_id))
            if not ran[-1]["ok"]:
                raise _NotProven
            return ran[-1]

        hardware, software = keys(device_id)
        result = None
        try:
            if hardware.has_stable_gpu_identity() and software.driver:     # else a new driver would go unnoticed
                store = os.environ.get("ROOP_RUNTIME_PROFILE_DIR") or os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "..", "models", "runtime_profiles")
                # Only what can change the answer: RAM, CPU affinity and FFmpeg cannot.
                key = hk.profile_key(
                    replace(hardware, cpu_quota=None, host_ram_bytes=None), replace(software, ffmpeg_build=None),
                    policy_version=_POLICY, model_artifacts={"probe": hashlib.sha256(_PROBE).hexdigest()},
                    shape=_SHAPE, provider=provider, plan="fp32")
                result = hk.ProfileCache(os.path.join(store, "device_checks.json")).get_or_build(key, check)
            else:
                check()
        except _NotProven:
            pass
        except OSError as error:
            _swallowed("roop/device_profile.py:store", error, "check not remembered; the next start runs it again")
        if result is None or ran:
            result = ran[-1] if ran else _run_check(provider, device_id)
        _results[provider, device_id] = {**result, "remembered": not ran}
        return dict(_results[provider, device_id])


def _headroom(device_id: int) -> dict:
    free = {"vram_free_bytes": None, "ram_available_bytes": None}
    try:
        import psutil
        free["ram_available_bytes"] = int(psutil.virtual_memory().available)
        import torch
        if torch.cuda.is_available():
            free["vram_free_bytes"] = int(torch.cuda.mem_get_info(device_id)[0])
    except Exception as error:
        _swallowed("roop/device_profile.py:headroom", error, "free memory reported as unknown", strict=False)
    return free


def recorded_digest(requested: str | None = None) -> str | None:
    """The profile's digest for a render record, or None before this process checked a provider (never checks one)."""
    return effective_profile(requested)["digest"] if _results else None


def effective_profile(requested: str | None = None, device_id: int = 0) -> dict:
    """The device's identity, provider decision and proof, with free memory kept apart from the digest.

    The GPU's UUID is only ever published inside a digest."""
    from roop.backend_manager import canonical_provider_decision
    decision = canonical_provider_decision(requested, device_id).as_dict()
    hardware, software = keys(device_id)
    with _lock:
        checks = {name: dict(value) for (name, device), value in _results.items() if device == device_id}
    stable = {
        "schema": 1,
        "hardware": hardware.digest(),
        "software": software.digest(),
        "decision": decision,
        "proven": sorted(name for name, value in checks.items() if value["ok"]),
    }
    return {
        **stable,
        "digest": hk._canonical_digest(stable),
        "unknown": sorted(name for key in (hardware, software) for name, value in hk._fields(key).items()
                          if value is None),
        "checks": checks,
        "headroom": _headroom(device_id),
    }
