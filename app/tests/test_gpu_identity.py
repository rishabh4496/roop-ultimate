"""CUDA device N of this process -> the right NVML handle (roop/gpu_identity.py).

NVML ignores CUDA_VISIBLE_DEVICES. Every distributed_render chunk worker is pinned with CUDA_VISIBLE_DEVICES=<GPU uuid>
and addresses its card as CUDA device 0, so `nvmlDeviceGetHandleByIndex(0)` read PHYSICAL GPU 0 while the models ran on
the worker's own GPU: the VRAM governor planned a worker on an 8 GB card against a 24 GB card's free memory. A fake
two-GPU NVML stands in for the second card this rig does not have; the last test runs against the real one.
"""
import os
import sys
import types

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import gpu_identity  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


GIB = 1024 ** 3
DEVICES = [  # PCI order, as NVML enumerates
    {"uuid": "GPU-aaaa1111-0000-0000-0000-000000000000", "total": 24 * GIB, "free": 20 * GIB},
    {"uuid": "GPU-bbbb2222-0000-0000-0000-000000000000", "total": 8 * GIB, "free": 3 * GIB},
]


def _fake_nvml():
    m = types.ModuleType("pynvml")
    m.nvmlInit = lambda: None
    m.nvmlDeviceGetCount = lambda: len(DEVICES)
    m.nvmlDeviceGetHandleByIndex = lambda i: DEVICES[int(i)]

    def by_uuid(u):
        u = u.decode() if isinstance(u, bytes) else u
        for d in DEVICES:
            if d["uuid"] == u:
                return d
        raise RuntimeError("NVML_ERROR_NOT_FOUND")
    m.nvmlDeviceGetHandleByUUID = by_uuid
    m.nvmlDeviceGetUUID = lambda h: h["uuid"].encode()
    m.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(total=h["total"], free=h["free"],
                                                                used=h["total"] - h["free"])
    return m


@pytest.fixture
def nvml(monkeypatch):
    fake = _fake_nvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)          # "torch has not initialised CUDA"
    return fake


def test_a_worker_pinned_to_the_second_gpu_reads_the_second_gpu(nvml, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", DEVICES[1]["uuid"])
    assert gpu_identity.nvml_handle(nvml, 0) is DEVICES[1]
    from roop import vram_governor
    free, used, total = vram_governor.query_vram_mb(0)
    assert total == 8 * 1024 and free == 3 * 1024, "the governor sized the worker from the other card"


def test_a_unique_uuid_prefix_is_accepted_like_cuda_accepts_it(nvml, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb")
    assert gpu_identity.nvml_handle(nvml, 0) is DEVICES[1]


def test_the_second_visible_device_is_the_second_token(nvml, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{DEVICES[1]['uuid']},{DEVICES[0]['uuid']}")
    assert gpu_identity.nvml_handle(nvml, 1) is DEVICES[0]


def test_an_integer_token_is_an_nvml_index_under_pci_bus_order(nvml, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert gpu_identity.nvml_handle(nvml, 0) is DEVICES[1]


def test_torch_s_own_uuid_decides_when_cuda_is_up(nvml, monkeypatch):
    props = types.SimpleNamespace(uuid=DEVICES[1]["uuid"][4:])        # torch prints it without "GPU-"
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True,
                                                             get_device_properties=lambda i: props))
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert gpu_identity.nvml_handle(nvml, 0) is DEVICES[1]


def test_without_any_mask_it_is_the_historical_index(nvml):
    assert gpu_identity.nvml_handle(nvml, 0) is DEVICES[0]
    assert gpu_identity.nvml_handle(nvml, 1) is DEVICES[1]


def test_the_real_device_resolves_by_its_uuid(monkeypatch):
    pynvml = pytest.importorskip("pynvml")
    try:
        pynvml.nvmlInit()
        first = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        pytest.skip("no NVIDIA GPU")
    uuid = pynvml.nvmlDeviceGetUUID(first)
    uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
    got = gpu_identity.nvml_handle(pynvml, 0)
    got_uuid = pynvml.nvmlDeviceGetUUID(got)
    assert (got_uuid.decode() if isinstance(got_uuid, bytes) else got_uuid) == uuid
