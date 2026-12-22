"""P8A: a provider is admitted only after it ran a network on this device with the right numbers."""
from __future__ import annotations

import json
import os
import sys
import types
from unittest import mock

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import backend_manager, device_profile, gpu_identity, gpu_preflight, predictor  # noqa: E402
from roop import hardware_key as hk  # noqa: E402

CPU, CUDA, TRT = "CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"
DML, ROCM = "DmlExecutionProvider", "ROCMExecutionProvider"
GPU_A = hk.HardwareKey(os="nt", platform="win32", arch="AMD64", gpu_backend="cuda", gpu_uuid="GPU-aaaa")
SOFT = hk.SoftwareKey(driver="600.1", runtime={"onnxruntime": "1.23.2"}, ffmpeg_build=None, app_schema=1)


class FakeOrt(types.ModuleType):
    """An onnxruntime whose accelerated sessions can lie in one chosen way."""

    def __init__(self, fault="", ran_on=None):
        super().__init__("onnxruntime")
        self.__version__, self.fault, self.ran_on, self.gpu_builds = "1.23.2", fault, ran_on, 0
        outer = self

        class SessionOptions:
            pass

        class InferenceSession:
            def __init__(self, _model, sess_options=None, providers=()):
                names = [p[0] if isinstance(p, tuple) else p for p in providers]
                self.first, self.options, self.names = names[0], sess_options, names
                if self.first != CPU:
                    outer.gpu_builds += 1
                    if outer.fault == "build":
                        raise RuntimeError("driver refused")

            def get_providers(self):
                return [CPU] if outer.fault == "dropped" and self.first != CPU else self.names

            def run(self, _outputs, feeds):
                value = feeds["X"] * 2
                if self.first != CPU and outer.fault == "run":
                    raise RuntimeError("device removed")
                if self.first != CPU and outer.fault == "wrong":
                    value = value + 0.5
                if self.first != CPU and outer.fault == "nan":
                    value = np.full_like(value, np.nan)
                return [value]

            def end_profiling(self):
                path = self.options.profile_file_prefix + ".json"
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump([{"cat": "Node", "name": f"n{i}_kernel_time", "args": {"provider": p, "op_name": "Conv"}}
                               for i, p in enumerate(outer.ran_on or [self.first] * 3)], handle)
                return path

        self.SessionOptions, self.InferenceSession = SessionOptions, InferenceSession


@pytest.fixture
def device(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOP_RUNTIME_PROFILE_DIR", str(tmp_path))
    state = {"hw": GPU_A, "sw": SOFT}
    monkeypatch.setattr(device_profile, "keys", lambda device_id=0: (state["hw"], state["sw"]))
    device_profile.forget_checks()

    def use(ort):
        monkeypatch.setitem(sys.modules, "onnxruntime", ort)
        device_profile.forget_checks()        # a new process
        return ort
    yield types.SimpleNamespace(use=use, state=state, dir=tmp_path)
    device_profile.forget_checks()


@pytest.mark.parametrize("fault, word", [("build", "driver refused"), ("dropped", "created"), ("run", "device removed"),
                                         ("wrong", "numerically_verified"), ("nan", "numerically_verified")])
def test_a_provider_that_lies_is_not_verified(device, fault, word):
    device.use(FakeOrt(fault))
    result = device_profile.verify_route(CUDA)
    assert result["ok"] is False and word in result["reason"]


def test_a_listed_provider_that_ran_nothing_is_not_verified(device):
    device.use(FakeOrt(ran_on=[CPU, CPU, CPU]))
    result = device_profile.verify_route(CUDA)
    assert result["ok"] is False and "operators_on_provider" in result["reason"]
    device.use(FakeOrt(ran_on=[CUDA, CPU, CUDA]))
    assert device_profile.verify_route(CUDA)["ok"] is False


def test_a_pass_is_remembered_across_starts_and_a_failure_is_not(device):
    device.use(FakeOrt("run"))
    assert not device_profile.verify_route(CUDA)["ok"]
    healthy = device.use(FakeOrt())
    assert device_profile.verify_route(CUDA)["ok"] and healthy.gpu_builds == 1
    again = device.use(FakeOrt())
    result = device_profile.verify_route(CUDA)
    assert result["ok"] and result["remembered"] and again.gpu_builds == 0


@pytest.mark.parametrize("change", ["driver", "card", "library"])
def test_a_new_driver_card_or_library_is_checked_again(device, change):
    device.use(FakeOrt())
    device_profile.verify_route(CUDA)
    if change == "card":
        device.state["hw"] = hk.replace(GPU_A, gpu_uuid="GPU-bbbb")
    elif change == "driver":
        device.state["sw"] = hk.replace(SOFT, driver="601.0")
    else:
        device.state["sw"] = hk.replace(SOFT, runtime={"onnxruntime": "1.24.0"})
    ort = device.use(FakeOrt())
    assert not device_profile.verify_route(CUDA)["remembered"] and ort.gpu_builds == 1


def test_a_card_without_a_stable_id_is_checked_every_start(device):
    device.state["hw"] = hk.replace(GPU_A, gpu_uuid=None)
    for _ in range(2):
        ort = device.use(FakeOrt())
        assert device_profile.verify_route(DML)["ok"] and ort.gpu_builds == 1


def test_an_unreadable_driver_version_is_never_remembered(device):
    device.state["sw"] = hk.replace(SOFT, driver=None)
    for _ in range(2):
        ort = device.use(FakeOrt())
        assert device_profile.verify_route(CUDA)["ok"] and ort.gpu_builds == 1


def test_a_gpu_that_was_busy_for_a_moment_gets_a_second_try(device):
    ort = device.use(FakeOrt("run"))
    real = device_profile._run_check

    def frees_up(provider, device_id):
        result = real(provider, device_id)
        ort.fault = ""
        return result
    with mock.patch.object(device_profile, "_run_check", frees_up):
        assert device_profile.verify_route(CUDA)["ok"]
    assert ort.gpu_builds == 2


def test_an_unwritable_or_damaged_store_never_blocks_a_working_gpu(device, monkeypatch):
    (device.dir / "device_checks.json").write_text("{broken", encoding="utf-8")
    device.use(FakeOrt())
    assert device_profile.verify_route(CUDA)["ok"]
    monkeypatch.setattr(hk.ProfileCache, "_write", mock.Mock(side_effect=PermissionError("in use")))
    device.state["sw"] = hk.replace(SOFT, driver="700")
    ort = device.use(FakeOrt())
    assert device_profile.verify_route(CUDA)["ok"] and ort.gpu_builds == 1


# --- the one provider decision -------------------------------------------------------------------

def _decide(requested, available, verified, *, cuda=False, trt_allowed=False):
    preflight = {"available_providers": available, "cuda_available": cuda, "tensorrt_session_usable": False,
                 "active_provider": CUDA if cuda else CPU, "failure_stage": "cuda_unavailable",
                 "failure_reason": "No CUDA-capable GPU detected by PyTorch runtime"}
    backend_manager.clear_probe_cache()
    with mock.patch("roop.gpu_preflight.get_preflight_result", return_value=preflight), \
            mock.patch.object(backend_manager, "is_trt_allowed_for_device", return_value=trt_allowed), \
            mock.patch.object(device_profile, "verify_route",
                              side_effect=lambda ep, device_id=0: {"ok": ep in verified, "reason": "probe failed"}):
        decision = backend_manager.canonical_provider_decision(requested)
    backend_manager.clear_probe_cache()
    return decision


@pytest.mark.parametrize("provider, trt_allowed", [(DML, False), (ROCM, False), (ROCM, True)])
def test_auto_uses_a_working_gpu_that_is_not_nvidia(provider, trt_allowed):
    assert _decide("auto", [provider, CPU], {provider}, trt_allowed=trt_allowed).active == provider


@pytest.mark.parametrize("requested", ["auto", "dml"])
def test_a_listed_directml_that_does_not_work_falls_to_cpu_with_the_reason(requested):
    decision = _decide(requested, [DML, CPU], set())
    assert decision.active == CPU and decision.degraded and "probe failed" in decision.degradation_reason


def test_coreml_by_name_is_used_when_it_works():
    assert _decide("coreml", ["CoreMLExecutionProvider", CPU], {"CoreMLExecutionProvider"}).active == "CoreMLExecutionProvider"


def test_auto_on_a_small_nvidia_card_still_means_cuda():
    decision = _decide("auto", [TRT, CUDA, DML, CPU], {DML}, cuda=True)
    assert (decision.active, decision.admitted) == (CUDA, "cuda")


# --- preflight -----------------------------------------------------------------------------------

@pytest.mark.parametrize("proven, active, usable", [({TRT, CUDA}, TRT, True), ({CUDA}, CUDA, False), (set(), CPU, False)])
def test_preflight_admits_only_what_was_proven(monkeypatch, proven, active, usable):
    ort = FakeOrt()
    ort.__file__, ort.get_available_providers = "/env/onnxruntime/__init__.py", lambda: [TRT, CUDA, CPU]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    monkeypatch.setattr(gpu_preflight, "_check_tensorrt_dlls", lambda _dirs: True)
    monkeypatch.setattr(device_profile, "verify_route",
                        lambda ep, device_id=0: {"ok": ep in proven, "reason": f"{ep} gave wrong numbers"})
    gpu_preflight.clear_preflight_cache()
    try:
        result = gpu_preflight.run_gpu_preflight(force_probe=True)
    finally:
        gpu_preflight.clear_preflight_cache()
    assert (result["active_provider"], result["tensorrt_session_usable"]) == (active, usable)
    assert usable or "wrong numbers" in result["failure_reason"]


# --- a session that quietly came up on the CPU ----------------------------------------------------

@pytest.mark.parametrize("provider", [DML, ROCM, "CoreMLExecutionProvider", CUDA])
def test_a_cpu_only_session_is_caught_for_every_gpu_provider(provider):
    session = types.SimpleNamespace(get_providers=lambda: [CPU])
    with pytest.raises(predictor.ProviderAssertionError):
        predictor.assert_session_providers(session, [provider, CPU], "m", strict=True)


# --- --cuda_device_id ----------------------------------------------------------------------------

@pytest.mark.parametrize("argv, masked, want_mask, want_argv", [
    (["run.py", "--cuda_device_id", "1"], None, "1", ["run.py", "--cuda_device_id", "0"]),
    (["run.py", "--cuda_device_id=1", "--x"], "GPU-aa,GPU-bb", "GPU-bb", ["run.py", "--cuda_device_id=0", "--x"]),
    (["run.py", "--cuda_device_id", "0"], None, None, ["run.py", "--cuda_device_id", "0"]),
    (["run.py", "--cuda_device_id", "0"], "GPU-aa,GPU-bb", "GPU-aa,GPU-bb", ["run.py", "--cuda_device_id", "0"]),
    (["run.py"], None, None, ["run.py"]),
    (["run.py", "--cuda_device_id", "1", "--cuda_device_id", "2"], None, "2",
     ["run.py", "--cuda_device_id", "1", "--cuda_device_id", "0"]),
    (["run.py", "--cuda_device_id", "5"], "0,1", "0,1", ["run.py", "--cuda_device_id", "5"]),
    (["run.py", "--cuda_device_id", "x"], None, None, ["run.py", "--cuda_device_id", "x"]),
])
def test_the_chosen_card_becomes_the_only_visible_one(argv, masked, want_mask, want_argv):
    env = {} if masked is None else {"CUDA_VISIBLE_DEVICES": masked}
    gpu_identity.pin_chosen_card(argv, env)
    assert env.get("CUDA_VISIBLE_DEVICES") == want_mask and argv == want_argv


def test_run_py_pins_the_card_before_anything_loads_cuda():
    with open(os.path.join(APP, "run.py"), encoding="utf-8") as handle:
        source = handle.read()
    assert source.index("pin_chosen_card(sys.argv") < source.index("_register_gpu_runtime_dirs()\n")


# --- the published profile -----------------------------------------------------------------------

def test_profile_separates_what_the_device_is_from_what_is_free_now(device, monkeypatch):
    device.use(FakeOrt())
    monkeypatch.setattr(device_profile, "_headroom", lambda device_id: {"vram_free_bytes": 5})
    with mock.patch.object(backend_manager, "canonical_provider_decision", return_value=backend_manager.CanonicalProviderState(
            "cuda", "cuda", (CUDA, CPU), CUDA, (CUDA, CPU), False, None, None)):
        device_profile.verify_route(CUDA)
        first = device_profile.effective_profile()
        monkeypatch.setattr(device_profile, "_headroom", lambda device_id: {"vram_free_bytes": 1})
        second = device_profile.effective_profile()
        device.state["hw"] = hk.replace(GPU_A, gpu_uuid="GPU-bbbb")
        third = device_profile.effective_profile()
    assert first["digest"] == second["digest"] != third["digest"]
    assert first["headroom"] != second["headroom"]
    assert "dedicated_bytes" in first["unknown"] and first["checks"][CUDA]["ok"]
    assert "GPU-aaaa" not in json.dumps(first)          # the serial-like ID never leaves the engine


def test_a_checkpoint_records_the_profile_but_never_starts_a_gpu_check(device, monkeypatch):
    import project_checkpoint
    monkeypatch.setattr(device_profile, "effective_profile", lambda *a, **k: {"digest": "abc"})
    cfg = types.SimpleNamespace(provider="cuda")
    recorded = lambda: project_checkpoint.runtime_identity({}, cfg)["hardware"]["device_profile"]  # noqa: E731
    assert recorded() is None                       # nothing was checked in this process
    device.use(FakeOrt())
    device_profile.verify_route(CUDA)
    assert recorded() == "abc"


def test_hardware_route_publishes_the_profile(monkeypatch):
    import routes_diagnostics
    fake = types.SimpleNamespace(cuda_available=True, gpu_name="Card", as_dict=lambda: {"gpu_name": "Card"})
    monkeypatch.setattr(routes_diagnostics, "_hardware_profile", lambda refresh=False: fake)
    monkeypatch.setattr(device_profile, "effective_profile", lambda *a, **k: {"digest": "abc"})
    assert routes_diagnostics.get_hardware_profile()["device_profile"] == {"digest": "abc"}


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
