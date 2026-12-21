"""Run a natively built TensorRT engine (``trt_graph_surgery.build_native_engine`` / ``tools/restorer_native_engine.py``).

ONNX Runtime's TensorRT provider cannot take a per-layer precision constraint (its only hook is the LayerNorm
FP32 fallback), so an engine with FP32 islands inside an FP16 network has to be built with the TensorRT API and run with
it. This is the smallest runner for a single-input, single-output, static-shape engine: one execution context, GPU
buffers owned by torch, FP32 linear I/O. It is NOT thread-safe: one instance per worker, or serialise calls.
"""
from __future__ import annotations

from roop.degrade import swallowed as _swallowed
import os
import hashlib
import json
import re
from pathlib import Path
from typing import Optional


_NATIVE_LOADED_MODELS: set[str] = set()

# Independent trusted build receipts keyed by resolved absolute engine path
# (empty by default). Adjacent mutable `<engine>.json` sidecars are never
# accepted as a trust root for engine deserialization.
TRUSTED_NATIVE_RECEIPTS: dict[str, dict[str, str]] = {}


def _normalize_name(name: str) -> str:
    n = name.lower().strip()
    for prefix in ("enhancer:", "swap:", "detector:", "mask:", "session:", "model:"):
        if n.startswith(prefix):
            n = n[len(prefix):]
    n = n.replace("++", "_plus_plus").replace("+", "_plus").replace("-", "_").replace(" ", "_")
    return n


def _model_keys(model_name_or_path: str) -> set[str]:
    keys: set[str] = set()
    s = str(model_name_or_path).strip()
    if not s:
        return keys

    base = os.path.basename(s)
    stem = os.path.splitext(base)[0].lower()
    keys.add(s.lower())
    keys.add(base.lower())
    keys.add(stem)

    norm_stem = _normalize_name(stem)
    keys.add(norm_stem)
    norm_base = _normalize_name(base)
    keys.add(norm_base)

    # Check sidecar JSON if it's an engine path or file
    json_path = None
    if s.endswith(".engine") or os.path.exists(s):
        candidate_json = os.path.splitext(s)[0] + ".json"
        if os.path.exists(candidate_json):
            json_path = candidate_json

    if json_path and os.path.isfile(json_path):
        try:
            import json
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                underlying = data.get("model")
                if underlying:
                    u_stem = os.path.splitext(os.path.basename(str(underlying)))[0].lower()
                    keys.add(u_stem)
                    keys.add(_normalize_name(u_stem))
        except Exception as _exc:
            _swallowed("roop/trt_native_runner.py:60", _exc, "sidecar json read fallback")

    # Directory components (e.g. .../restoreformer_plus_plus/engines/...)
    parts = [p.lower() for p in os.path.normpath(s).split(os.sep) if p]
    for part in parts:
        keys.add(part)
        keys.add(_normalize_name(part))

    # Canonical aliases mapping
    if any("restoreformer" in k for k in keys):
        keys.update({
            "restoreformer",
            "restoreformer++",
            "restoreformer_plus_plus",
            "restoreformer_single_output",
            "restoreformerplusplus",
        })

    return keys


def register_native_loaded(model_name_or_path: str) -> None:
    _NATIVE_LOADED_MODELS.update(_model_keys(model_name_or_path))


def unregister_native_loaded(model_name_or_path: str) -> None:
    _NATIVE_LOADED_MODELS.difference_update(_model_keys(model_name_or_path))


def is_native_loaded(model_name_or_path: str) -> bool:
    query_keys = _model_keys(model_name_or_path)
    return bool(query_keys & _NATIVE_LOADED_MODELS)


def admitted_native_engine_bytes(
    engine_path: str,
    onnx_path: str,
    *,
    trusted_receipt: Optional[dict] = None,
) -> bytes:
    """Return native engine bytes only when an independent trusted receipt pins them.

    An adjacent mutable ``<engine>.json`` sidecar can be forged alongside a
    replacement engine file and is never used as the trust root.
    """
    from roop.model_integrity import _reject_link_components, require_admitted_model_file, sha256_file

    source = Path(require_admitted_model_file(onnx_path))
    engine = Path(os.path.abspath(engine_path))
    _reject_link_components(str(engine))
    if not engine.is_file():
        raise RuntimeError("native engine requires a regular engine file")
    receipt = (
        trusted_receipt
        if trusted_receipt is not None
        else TRUSTED_NATIVE_RECEIPTS.get(os.path.normcase(str(engine)))
    )
    if not isinstance(receipt, dict):
        raise RuntimeError(
            "native engine adoption is disabled: no independent trusted build receipt exists"
        )
    engine_digest = receipt.get("engine_sha256")
    source_digest = receipt.get("source_sha256")
    if (not isinstance(engine_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", engine_digest)
            or not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest)):
        raise RuntimeError("independent native engine receipt lacks pinned engine and source SHA-256 values")
    if source_digest != sha256_file(source):
        raise RuntimeError("native engine was built from different ONNX bytes")
    engine_bytes = engine.read_bytes()
    if hashlib.sha256(engine_bytes).hexdigest() != engine_digest:
        raise RuntimeError("native engine bytes do not match their independent trusted receipt")
    return engine_bytes


class NativeEngine:
    def __init__(self, engine_path: str, device_id: int = 0,
                 primary_output: Optional[str] = None, *, engine_bytes: bytes | None = None):
        if engine_bytes is None:
            raise RuntimeError("native engine requires digest-verified bytes")
        import tensorrt as trt
        import torch
        self._trt, self._torch = trt, torch
        self.path = os.path.abspath(engine_path)
        register_native_loaded(self.path)
        if primary_output is None:      # the builder records which output is the real one next to the engine
            try:
                import json
                with open(os.path.splitext(self.path)[0] + ".json", "r", encoding="utf-8") as handle:
                    primary_output = json.load(handle).get("primary_output") or None
            except (OSError, ValueError):
                pass
        self.device = torch.device(f"cuda:{int(device_id)}")
        with torch.cuda.device(self.device):
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(engine_bytes)
            if self.engine is None:
                raise RuntimeError(f"could not deserialize TensorRT engine {self.path}")
            self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        # Extra outputs are "anchors": tensors exposed so the builder keeps them in FP32 (see tools/restorer_native_engine.py
        # --anchor-*). They are written to scratch buffers and ignored; the real output is the one named by `primary_output`
        # (the engine's `.json` sidecar records it) or the only one.
        if len(inputs) != 1 or not outputs or (len(outputs) > 1 and primary_output not in outputs):
            raise RuntimeError(f"expected one input and one output (or primary_output among {outputs}), got {inputs}")
        self.input_name = inputs[0]
        self.output_name = primary_output if len(outputs) > 1 else outputs[0]
        self._scratch = {}
        self.in_shape = tuple(self.context.get_tensor_shape(self.input_name))
        self.out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        if any(d < 0 for d in self.in_shape + self.out_shape):
            raise RuntimeError(f"dynamic shapes are not supported: {self.in_shape} -> {self.out_shape}")
        dtype = lambda n: trt.nptype(self.engine.get_tensor_dtype(n))
        import numpy as np
        if dtype(self.input_name) != np.float32 or dtype(self.output_name) != np.float32:
            raise RuntimeError("engine I/O must be FP32 (build without DIRECT_IO)")
        self._x = torch.empty(self.in_shape, dtype=torch.float32, device=self.device)
        self._y = torch.empty(self.out_shape, dtype=torch.float32, device=self.device)
        self.context.set_tensor_address(self.input_name, self._x.data_ptr())
        self.context.set_tensor_address(self.output_name, self._y.data_ptr())
        for extra in (o for o in outputs if o != self.output_name):
            shape = tuple(self.context.get_tensor_shape(extra))
            if any(d < 0 for d in shape):
                raise RuntimeError(f"anchor output {extra} has a dynamic shape {shape}")
            dt = torch.float16 if self.engine.get_tensor_dtype(extra) == trt.DataType.HALF else torch.float32
            self._scratch[extra] = torch.empty(shape, dtype=dt, device=self.device)
            self.context.set_tensor_address(extra, self._scratch[extra].data_ptr())
        self._stream = torch.cuda.Stream(device=self.device)

    def run_device(self, x):
        """x: a float32 CUDA tensor of the engine's input shape. Returns the (reused) output tensor, synchronised."""
        torch = self._torch
        with torch.cuda.stream(self._stream):
            self._x.copy_(x, non_blocking=True)
            if not self.context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("TensorRT execute_async_v3 failed")
        self._stream.synchronize()
        return self._y

    def run(self, array):
        """array: float32 numpy of the input shape -> numpy output (a copy)."""
        torch = self._torch
        x = torch.from_numpy(array).to(self.device)
        return self.run_device(x).cpu().numpy()

    def time_ms(self, x_t, iters: int = 20, warm: int = 3) -> float:
        """Mean ms per call with GPU-resident input and output (same method as the ORT IOBinding timing)."""
        torch = self._torch
        with torch.cuda.stream(self._stream):
            self._x.copy_(x_t)
        for _ in range(warm):
            self.context.execute_async_v3(self._stream.cuda_stream)
        self._stream.synchronize()
        import time
        t0 = time.perf_counter()
        for _ in range(iters):
            self.context.execute_async_v3(self._stream.cuda_stream)
        self._stream.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    def close(self):
        unregister_native_loaded(self.path)
        self.context = None
        self.engine = None
        self._x = self._y = None


__all__ = ["NativeEngine", "is_native_loaded", "register_native_loaded", "unregister_native_loaded"]


# ── an onnxruntime-shaped session over a NativeEngine ───────────────────────────────────────────────────────────────
class _Meta:
    def __init__(self, name, shape, type_="tensor(float)"):
        self.name, self.shape, self.type = name, list(shape), type_


class _Binding:
    """The slice of ORT's IOBinding the restorer processors use: bind a host input, bind an output, copy it back."""

    def __init__(self, session):
        self._s = session
        self._x = None
        self._y = None

    def bind_cpu_input(self, _name, array):
        self._x = array

    def bind_output(self, _name, _device=None, *args, **kwargs):
        return None

    def copy_outputs_to_cpu(self):
        return [self._y]


class NativeSession:
    """Lets a processor written against an ORT session (``run_with_iobinding`` + ``io_binding``) run a native engine.

    Opt-in and experimental: ``ROOP_RESTORER_NATIVE_ENGINE`` in the RestoreFormer++ / Restore Ultra processors. The engine
    is the one place a per-layer FP32 island can live, because the ORT TensorRT provider has no per-layer precision.
    """

    def __init__(self, engine_path: str, device_id: int = 0, input_name: str = "input",
                 onnx_path=None, providers=(), *, trusted_receipt: Optional[dict] = None):
        self.engine_path = engine_path      # aux_canary keys its verdict on this file's content
        if not onnx_path:
            raise RuntimeError("native engine requires an admitted ONNX source path")
        engine_bytes = admitted_native_engine_bytes(
            engine_path, onnx_path, trusted_receipt=trusted_receipt,
        )
        self.engine = NativeEngine(engine_path, device_id, engine_bytes=engine_bytes)
        self._in = _Meta(input_name, self.engine.in_shape)
        self._out = _Meta("output", self.engine.out_shape)
        self._onnx_path = onnx_path
        self._providers = providers
        self._cuda_replay = None

    def get_inputs(self):
        return [self._in]

    def get_outputs(self):
        return [self._out]

    def get_providers(self):
        return ["TensorrtNativeEngine"]

    def get_provider_options(self):
        return {}

    def run(self, output_names, feed):
        """ORT's ``run`` shape, so ``aux_canary`` can put a native engine through the same canary as an ORT one.

        Until this existed the opt-in native engine was the one restorer path no canary could check: it has no ORT session to hand
        to ``aux_canary.check_session``, and the processors skipped the canary for it.
        """
        x = next(iter(feed.values())).astype("float32", copy=False).reshape(self.engine.in_shape)
        if self._onnx_path is None:
            return [self.engine.run(x)]
        from roop.trt_health import cuda_replay_session, run_with_cuda_replay, validate

        def replay():
            if self._cuda_replay is None:
                self._cuda_replay = cuda_replay_session(self._onnx_path, self._providers)
            name = self._cuda_replay.get_inputs()[0].name
            return validate(self._cuda_replay.run(None, {name: x})[:1], reject_zero=False)

        return run_with_cuda_replay(self._onnx_path, lambda: [self.engine.run(x)], replay)

    def io_binding(self):
        return _Binding(self)

    def run_with_iobinding(self, binding):
        binding._y = self.run(None, {self._in.name: binding._x})[0]

    def close(self):
        if self.engine is not None:
            self.engine.close()


__all__ += ["NativeSession"]
