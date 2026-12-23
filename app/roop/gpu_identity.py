"""Which physical GPU is CUDA device N of THIS process? (NVML does not know.)

WHY. NVML enumerates every GPU in PCI-bus order and ignores ``CUDA_VISIBLE_DEVICES``. CUDA, ONNX Runtime, TensorRT and
FFmpeg's NVDEC/NVENC all honour it. So a process started with ``CUDA_VISIBLE_DEVICES=<uuid of GPU 1>`` - which is exactly
how ``roop/distributed_render.py`` pins every chunk worker - runs its models on GPU 1 while
``pynvml.nvmlDeviceGetHandleByIndex(0)`` reads GPU 0. The VRAM governor's batch cap, the memory selector's limits and
the dashboard's GPU line were then sized from (and showed) the WRONG card: on a host whose GPU 0 has more free memory
than GPU 1, the GPU 1 worker is planned against GPU 0's headroom. Found 2026-12-08 auditing the multi-GPU path
(``app/tests/test_gpu_identity.py`` pins it; one-GPU hosts are unaffected, NVML index 0 is the only card).

``nvml_handle(pynvml, ordinal)`` returns the NVML handle of CUDA device ``ordinal`` as this process sees it:

  1. ``CUDA_VISIBLE_DEVICES`` set: its ``ordinal``-th token. ``GPU-``/``MIG-`` UUIDs (or a unique UUID prefix, which CUDA
     also accepts) are looked up by UUID; an integer token is an NVML index only under ``CUDA_DEVICE_ORDER=PCI_BUS_ID``
     (CUDA's default order is fastest-first, which NVML cannot reproduce), else step 2 decides.
  2. torch has already initialised CUDA: the device's UUID from ``torch.cuda.get_device_properties`` (no new context).
  3. otherwise NVML index ``ordinal`` - the historical behaviour, exact on a one-GPU host.
"""
from __future__ import annotations

import os
import sys
from typing import Any, List, Optional


def _tokens() -> Optional[List[str]]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    return [t.strip() for t in raw.split(",") if t.strip()]


def _as_text(value: Any) -> str:
    return value.decode() if isinstance(value, (bytes, bytearray)) else str(value)


def _by_uuid(nvml: Any, token: str):
    try:
        return nvml.nvmlDeviceGetHandleByUUID(token.encode() if isinstance(token, str) else token)
    except Exception as error:   # a prefix, not a full UUID, lands here; the scan below resolves it
        from roop.degrade import swallowed
        swallowed("roop/gpu_identity.py:_by_uuid", error, "full-UUID lookup missed; trying a prefix scan", strict=False)
    # a unique prefix (CUDA accepts "GPU-3f8c" for a full UUID)
    matches = []
    for i in range(int(nvml.nvmlDeviceGetCount())):
        handle = nvml.nvmlDeviceGetHandleByIndex(i)
        if _as_text(nvml.nvmlDeviceGetUUID(handle)).startswith(token):
            matches.append(handle)
    return matches[0] if len(matches) == 1 else None


def _torch_uuid(ordinal: int) -> Optional[str]:
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return None
        uuid = str(torch.cuda.get_device_properties(int(ordinal)).uuid)
        return uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid
    except Exception as error:
        from roop.degrade import swallowed
        swallowed("roop/gpu_identity.py:_torch_uuid", error, "no torch device UUID; NVML falls back to the index", strict=False)
        return None


def pin_chosen_card(argv: List[str], environ: Any = os.environ) -> None:
    """``--cuda_device_id N`` -> make card N the only visible one, and N = 0.

    Some 25 places (settings, memory limits, NVDEC, diagnostics) read device 0, and the settings are built before the
    option is applied, so a second card ran with the first card's provider decision and memory tier. Must run before
    anything loads CUDA. An index outside an existing mask is left for CUDA to refuse."""
    for i, arg in reversed(list(enumerate(argv))):      # argparse uses the last one
        name, joined, value = arg.partition("=")
        if name != "--cuda_device_id" or not (joined or i + 1 < len(argv)):
            continue
        value = value if joined else argv[i + 1]
        mask = environ.get("CUDA_VISIBLE_DEVICES")
        tokens = None if mask is None else [t.strip() for t in mask.split(",") if t.strip()]
        if not value.isdigit() or int(value) == 0 or (tokens is not None and int(value) >= len(tokens)):
            return
        environ["CUDA_VISIBLE_DEVICES"] = value if tokens is None else tokens[int(value)]
        if joined:
            argv[i] = name + "=0"
        else:
            argv[i + 1] = "0"
        return


def nvml_handle(nvml: Any, ordinal: int = 0):
    """NVML handle of CUDA device ``ordinal`` of this process (see the module docstring). ``nvml`` is the initialised
    pynvml module. Raises whatever NVML raises when no device answers, like ``nvmlDeviceGetHandleByIndex`` did."""
    ordinal = int(ordinal)
    tokens = _tokens()
    if tokens is not None and ordinal < len(tokens):
        token = tokens[ordinal]
        if token.upper().startswith(("GPU-", "MIG-")):
            handle = _by_uuid(nvml, token)
            if handle is not None:
                return handle
        elif token.isdigit() and os.environ.get("CUDA_DEVICE_ORDER", "").upper() == "PCI_BUS_ID":
            return nvml.nvmlDeviceGetHandleByIndex(int(token))
    uuid = _torch_uuid(ordinal)
    if uuid is not None:
        handle = _by_uuid(nvml, uuid)
        if handle is not None:
            return handle
    if tokens is not None and ordinal < len(tokens) and tokens[ordinal].isdigit():
        # Best guess without PCI_BUS_ID order: the index the user named (exact whenever both orders agree).
        return nvml.nvmlDeviceGetHandleByIndex(int(tokens[ordinal]))
    return nvml.nvmlDeviceGetHandleByIndex(ordinal)


_FULL_GPU_UUID_LEN = len("GPU-") + 36


def smi_id(ordinal: int = 0) -> str:
    """The ``nvidia-smi --id=`` value for CUDA device ``ordinal`` of this process.

    nvidia-smi is NVML underneath: its ``--id=N`` is the N-th GPU in PCI order whatever ``CUDA_VISIBLE_DEVICES`` says,
    so ``--id=0`` in a distributed worker pinned to GPU 1 read GPU 0. It accepts a FULL UUID (``GPU-`` + 36 chars),
    not the prefix CUDA also accepts ("No devices were found"). Resolution mirrors ``nvml_handle``: the mask's full
    UUID, a PCI-order index, torch's UUID for the device, then the mask's own token, then ``ordinal``.
    """
    ordinal = int(ordinal)
    tokens = _tokens()
    token = tokens[ordinal] if tokens is not None and ordinal < len(tokens) else None
    if token is not None:
        if token.upper().startswith("GPU-") and len(token) >= _FULL_GPU_UUID_LEN:
            return token
        if token.isdigit() and os.environ.get("CUDA_DEVICE_ORDER", "").upper() == "PCI_BUS_ID":
            return token
    uuid = _torch_uuid(ordinal)
    if uuid is not None and uuid.upper().startswith("GPU-"):
        return uuid
    return token if token is not None else str(ordinal)
