"""P8A pure hardware key, provider admission and profile cache (roop/hardware_key.py)."""
import json
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import hardware_key as hk  # noqa: E402

GPU = hk.HardwareKey(os="win32", platform="win", arch="x64", gpu_backend="cuda", gpu_uuid="GPU-abc", dedicated_bytes=12 * 2**30)
ALL_OK = {step: True for step in hk.PROBE_STEPS}
SW = hk.SoftwareKey(driver="555", runtime={"ort": "1.23.2"}, ffmpeg_build="x", app_schema=1)


def test_digest_is_stable_and_changes_with_identity():
    assert GPU.digest() == hk.HardwareKey(**hk._fields(GPU)).digest()
    other = hk.HardwareKey(**{**hk._fields(GPU), "gpu_uuid": "GPU-xyz"})
    assert other.digest() != GPU.digest()


def test_gpu_index_is_not_identity():
    index_only = hk.HardwareKey(os="win32", platform="win", arch="x64", gpu_backend="cuda", gpu_uuid="0")
    assert not index_only.has_stable_gpu_identity()
    assert GPU.has_stable_gpu_identity()


@pytest.mark.parametrize("field", ["cpu_quota", "host_ram_bytes", "dedicated_bytes"])
def test_negative_or_nonint_capacity_is_rejected(field):
    with pytest.raises(ValueError):
        hk.HardwareKey(os="a", platform="b", arch="c", **{field: -1})
    with pytest.raises(ValueError):
        hk.HardwareKey(os="a", platform="b", arch="c", **{field: True})


def test_full_probe_admits_but_not_active_until_operators_confirmed():
    st = hk.admit_provider(GPU, "cuda", ALL_OK, explicit_gpu=True)
    assert st.admitted and not st.active and st.fallback is None
    active = hk.confirm_active(st, ops_on_requested=10, ops_total=10)
    assert active.active
    partial = hk.confirm_active(st, ops_on_requested=9, ops_total=10)
    assert not partial.active and partial.fallback == "operator_fallback"


@pytest.mark.parametrize("bad", [None, False])
def test_any_probe_step_not_exactly_true_refuses(bad):
    probe = dict(ALL_OK, warmed=bad)
    st = hk.admit_provider(GPU, "cuda", probe, explicit_gpu=True)
    assert not st.admitted and "warmed" in st.reason


def test_missing_probe_step_is_never_admitted():
    st = hk.admit_provider(GPU, "cuda", {}, explicit_gpu=False, cpu_route_qualified=True)
    assert not st.admitted and st.fallback == "cpu"


def test_explicit_gpu_never_silently_runs_cpu():
    st = hk.admit_provider(GPU, "cuda", {}, explicit_gpu=True, cpu_route_qualified=True)
    assert st.fallback is None and "no CPU substitution" in st.reason


def test_unknown_gpu_identity_is_not_admitted_even_with_probe():
    anon = hk.HardwareKey(os="win32", platform="win", arch="x64", gpu_backend="cuda")
    st = hk.admit_provider(anon, "cuda", ALL_OK, explicit_gpu=False, cpu_route_qualified=True)
    assert not st.admitted and st.fallback == "cpu"


def test_profile_key_changes_with_device_and_plan():
    kw = dict(policy_version="p1", model_artifacts={"swap": "h1"}, shape=(1, 3, 128, 128), provider="cuda", plan="a")
    base = hk.profile_key(GPU, SW, **kw)
    assert base == hk.profile_key(GPU, SW, **kw)
    assert base != hk.profile_key(GPU, SW, **dict(kw, plan="b"))
    other = hk.HardwareKey(**{**hk._fields(GPU), "gpu_uuid": "GPU-other"})
    assert base != hk.profile_key(other, SW, **kw)


def test_cache_builds_once_then_serves_digest_valid_payload(tmp_path):
    cache = hk.ProfileCache(tmp_path / "profiles.json")
    calls = []

    def build():
        calls.append(1)
        return {"plan": "a"}

    assert cache.get_or_build("k", build) == {"plan": "a"}
    assert cache.get_or_build("k", build) == {"plan": "a"}
    assert len(calls) == 1


def test_tampered_entry_fails_digest_and_is_rebuilt(tmp_path):
    path = tmp_path / "profiles.json"
    cache = hk.ProfileCache(path)
    cache.get_or_build("k", lambda: {"plan": "a"})
    data = json.loads(path.read_text(encoding="utf-8"))
    data["entries"]["k"]["payload"] = {"plan": "forged"}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cache.get_or_build("k", lambda: {"plan": "fresh"}) == {"plan": "fresh"}


def test_corrupt_file_is_treated_as_empty_and_invalidate_keeps_others(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text("not json", encoding="utf-8")
    cache = hk.ProfileCache(path)
    assert cache.get_or_build("a", lambda: {"v": 1}) == {"v": 1}
    cache.get_or_build("b", lambda: {"v": 2})
    assert cache.invalidate("a") is True
    assert cache.invalidate("a") is False
    assert cache.get_or_build("b", lambda: {"v": 9}) == {"v": 2}


def test_build_returning_none_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        hk.ProfileCache(tmp_path / "p.json").get_or_build("k", lambda: None)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
