"""CUDA-Graph-safe, thread-safe ONNX Runtime IOBinding slot pool for UltraMax.

Remediates:
1. ORT #20050 stale-frame replay under enable_cuda_graph / trt_cuda_graph_enable
   by holding persistent fixed-address PyTorch CUDA buffers bound ONCE per slot.
2. ORT #14942 / CUDA error 901 (BFCArena allocation during graph capture) by
   executing one graph-free warmup run with gpu_graph_id=-1 prior to capture.
3. Cross-stream race & multi-worker buffer aliasing by ordering caller/ORT streams
   via wait_stream/record_stream (when user_compute_stream is shared) or explicit
   synchronize_inputs/outputs, and copying to a caller-owned FP32 tensor before
   releasing the per-slot lock.
4. CodeFormer dynamic `w` shape/dtype mismatches & FP16 NaN/Inf sanitization.
5. Clean device-agnostic fallback for DirectML, ROCm, MPS, and CPU-only CI,
   plus deterministic teardown for leak-free single-process test suites.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np

from roop.degrade import swallowed as _swallowed

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only minimal envs
    torch = None  # type: ignore

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore


def _np_to_torch_dtype(np_dtype: Any):
    if torch is None:
        return None
    dt = np.dtype(np_dtype)
    if dt == np.float16:
        return torch.float16
    if dt == np.float32:
        return torch.float32
    if dt == np.float64:
        return torch.float64
    if dt == np.int64:
        return torch.int64
    if dt == np.int32:
        return torch.int32
    raise TypeError(f"Unsupported ONNX/PyTorch dtype: {dt}")


def _ort_type_to_np(ort_type: str) -> np.dtype:
    mapping = {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(uint8)": np.uint8,
    }
    return np.dtype(mapping.get(ort_type, np.float32))


def _resolve_static_shape(
    raw_shape: Any,
    fallback: Tuple[int, ...],
) -> Tuple[int, ...]:
    if not raw_shape:
        return tuple(fallback)
    resolved = []
    for idx, dim in enumerate(raw_shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        elif idx < len(fallback):
            resolved.append(int(fallback[idx]))
        else:
            resolved.append(1)
    return tuple(resolved)


class UltraMaxCudaSlot:
    """Persistent fixed-address CUDA IOBinding slot safe for CUDA Graphs & TRT."""

    def __init__(
        self,
        session: Any,
        device_id: int = 0,
        input_shape: Tuple[int, ...] = (1, 3, 512, 512),
        output_shape: Tuple[int, ...] = (1, 3, 512, 512),
        use_user_stream: bool = False,
        cuda_stream: Any = None,
        enable_cuda_graph: bool = True,
    ) -> None:
        self._session = session
        self._device_id = int(device_id)
        self._use_user_stream = bool(use_user_stream and cuda_stream is not None)
        self._stream = cuda_stream
        self._enable_cuda_graph = bool(enable_cuda_graph)
        self._lock = threading.Lock()
        self._closed = False
        self._warmed_up = False

        # Inspect exact ONNX session IO metadata (handles CodeFormer dynamic `w`)
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        self.img_in_name: str = inputs[0].name
        self.img_in_np_dtype: np.dtype = _ort_type_to_np(inputs[0].type)
        self._input_shape: Tuple[int, ...] = _resolve_static_shape(
            getattr(inputs[0], "shape", None), input_shape
        )

        self.w_in_name: Optional[str] = inputs[1].name if len(inputs) > 1 else None
        self.w_in_np_dtype: Optional[np.dtype] = (
            _ort_type_to_np(inputs[1].type) if len(inputs) > 1 else None
        )
        self.w_in_shape: Tuple[int, ...] = ()
        if len(inputs) > 1:
            raw_w = getattr(inputs[1], "shape", None) or []
            self.w_in_shape = tuple(
                1 if (d is None or isinstance(d, str) or int(d) <= 0) else int(d)
                for d in raw_w
            )

        self.out_name: str = outputs[0].name
        self.out_np_dtype: np.dtype = _ort_type_to_np(outputs[0].type)
        self._output_shape: Tuple[int, ...] = _resolve_static_shape(
            getattr(outputs[0], "shape", None), output_shape
        )

        providers = list(session.get_providers()) if hasattr(session, "get_providers") else []
        self._is_cuda = (
            torch is not None
            and torch.cuda.is_available()
            and any(p in providers for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider"))
        )

        self._static_in = None
        self._static_w = None
        self._static_out = None
        self._io_binding = None
        self._async_run_options = None
        self._in_ptr: int = 0
        self._out_ptr: int = 0

        if self._is_cuda:
            self._init_cuda_buffers()

    @property
    def is_cuda(self) -> bool:
        return self._is_cuda

    def _init_cuda_buffers(self) -> None:
        dev = torch.device(f"cuda:{self._device_id}")
        in_dtype = _np_to_torch_dtype(self.img_in_np_dtype)
        out_dtype = _np_to_torch_dtype(self.out_np_dtype)

        self._static_in = torch.zeros(
            self._input_shape, dtype=in_dtype, device=dev
        ).contiguous()
        self._static_out = torch.empty(
            self._output_shape, dtype=out_dtype, device=dev
        ).contiguous()
        self._in_ptr = int(self._static_in.data_ptr())
        self._out_ptr = int(self._static_out.data_ptr())

        io_binding = self._session.io_binding()
        io_binding.bind_input(
            name=self.img_in_name,
            device_type="cuda",
            device_id=self._device_id,
            element_type=self.img_in_np_dtype.type,
            shape=self._input_shape,
            buffer_ptr=self._in_ptr,
        )
        if self.w_in_name is not None and self.w_in_np_dtype is not None:
            w_dtype = _np_to_torch_dtype(self.w_in_np_dtype)
            # Supports scalar () as well as (1,) / (1, 1) CodeFormer exports
            self._static_w = torch.full(
                self.w_in_shape, 0.5, dtype=w_dtype, device=dev
            ).contiguous()
            io_binding.bind_input(
                name=self.w_in_name,
                device_type="cuda",
                device_id=self._device_id,
                element_type=self.w_in_np_dtype.type,
                shape=tuple(self._static_w.shape),
                buffer_ptr=int(self._static_w.data_ptr()),
            )

        io_binding.bind_output(
            name=self.out_name,
            device_type="cuda",
            device_id=self._device_id,
            element_type=self.out_np_dtype.type,
            shape=self._output_shape,
            buffer_ptr=self._out_ptr,
        )
        self._io_binding = io_binding

        if ort is not None and self._use_user_stream:
            try:
                ro = ort.RunOptions()
                ro.add_run_config_entry("disable_synchronize_execution_providers", "1")
                self._async_run_options = ro
            except Exception:
                self._async_run_options = None

    def _run_warmup_if_needed(self) -> None:
        if self._warmed_up or not self._is_cuda:
            return
        # Fix ORT #14942 / CUDA error 901: execute 1 graph-free run first so BFCArena
        # (and first-inference TRT builds) settle BEFORE CUDA Graph capture begins.
        if ort is not None and self._enable_cuda_graph:
            ro_warmup = ort.RunOptions()
            try:
                ro_warmup.add_run_config_entry("gpu_graph_id", "-1")
            except Exception as exc:
                _swallowed(
                    "ultramax_cuda_slot.warmup_gpu_graph_id",
                    exc,
                    "running warmup without gpu_graph_id=-1",
                )
                ro_warmup = None
            if self._use_user_stream and self._stream is not None:
                with torch.cuda.stream(self._stream):
                    if ro_warmup is not None:
                        self._session.run_with_iobinding(self._io_binding, ro_warmup)
                    else:
                        self._session.run_with_iobinding(self._io_binding)
            else:
                self._io_binding.synchronize_inputs()
                if ro_warmup is not None:
                    self._session.run_with_iobinding(self._io_binding, ro_warmup)
                else:
                    self._session.run_with_iobinding(self._io_binding)
                self._io_binding.synchronize_outputs()
        self._warmed_up = True

    def infer_cuda(
        self,
        inp_tensor: Any,
        fidelity_w: float = 0.5,
        out_buffer: Optional[Any] = None,
    ) -> Any:
        """Execute UltraMax on GPU with zero stale-frame / stream-race / aliasing hazards.

        Returns a caller-owned contiguous CUDA FP32 tensor (sanitized of NaN/Inf)
        so releasing the slot lock never races with downstream realism/chroma passes.
        """
        if not self._is_cuda:
            raise RuntimeError("infer_cuda() called on non-CUDA session; use infer_numpy().")
        with self._lock:
            if self._closed:
                raise RuntimeError("UltraMaxCudaSlot has been closed.")
            assert self._static_in.data_ptr() == self._in_ptr, "CUDA graph input address mutated!"
            assert self._static_out.data_ptr() == self._out_ptr, "CUDA graph output address mutated!"

            self._run_warmup_if_needed()

            if self._use_user_stream and self._stream is not None:
                caller_stream = torch.cuda.current_stream(self._device_id)
                cross_stream = caller_stream.cuda_stream != self._stream.cuda_stream
                if cross_stream:
                    self._stream.wait_stream(caller_stream)
                with torch.cuda.stream(self._stream):
                    if cross_stream and inp_tensor.is_cuda:
                        inp_tensor.record_stream(self._stream)
                    self._static_in.copy_(inp_tensor, non_blocking=True)
                    if self._static_w is not None:
                        self._static_w.fill_(float(fidelity_w))
                    if self._async_run_options is not None:
                        self._session.run_with_iobinding(
                            self._io_binding, self._async_run_options
                        )
                    else:
                        self._session.run_with_iobinding(self._io_binding)
                    if (
                        out_buffer is None
                        or out_buffer.shape != self._static_out.shape
                        or out_buffer.device != self._static_out.device
                        or out_buffer.dtype != torch.float32
                    ):
                        result = torch.empty(
                            self._output_shape,
                            dtype=torch.float32,
                            device=self._static_out.device,
                        )
                    else:
                        result = out_buffer
                    result.copy_(self._static_out, non_blocking=True)
                    torch.nan_to_num_(result, nan=0.0, posinf=1.0, neginf=-1.0)
                    if cross_stream:
                        result.record_stream(caller_stream)
                if cross_stream:
                    caller_stream.wait_stream(self._stream)
                return result

            # ORT owns its internal CUDA stream: enforce ordering before & after Run()
            self._static_in.copy_(inp_tensor, non_blocking=False)
            if self._static_w is not None:
                self._static_w.fill_(float(fidelity_w))
            torch.cuda.current_stream(self._device_id).synchronize()
            self._io_binding.synchronize_inputs()
            self._session.run_with_iobinding(self._io_binding)
            self._io_binding.synchronize_outputs()
            if (
                out_buffer is None
                or out_buffer.shape != self._static_out.shape
                or out_buffer.device != self._static_out.device
                or out_buffer.dtype != torch.float32
            ):
                result = torch.empty(
                    self._output_shape,
                    dtype=torch.float32,
                    device=self._static_out.device,
                )
            else:
                result = out_buffer
            result.copy_(self._static_out, non_blocking=False)
            torch.nan_to_num_(result, nan=0.0, posinf=1.0, neginf=-1.0)
            # A copy within the card is only queued: wait, or the next worker's face could overwrite its source.
            torch.cuda.current_stream(self._device_id).synchronize()
            return result

    def infer_numpy(self, inp_np: np.ndarray, fidelity_w: float = 0.5) -> np.ndarray:
        """Device-agnostic fallback for DirectML, ROCm, MPS, and CPU-only CI."""
        with self._lock:
            if self._closed:
                raise RuntimeError("UltraMaxCudaSlot has been closed.")
            feed: Dict[str, Any] = {
                self.img_in_name: np.ascontiguousarray(inp_np, dtype=self.img_in_np_dtype)
            }
            if self.w_in_name is not None and self.w_in_np_dtype is not None:
                feed[self.w_in_name] = np.full(
                    self.w_in_shape, fidelity_w, dtype=self.w_in_np_dtype
                )
            out = self._session.run([self.out_name], feed)[0]
            return np.nan_to_num(
                out.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0
            )

    def close(self) -> None:
        with self._lock:
            if self._use_user_stream and self._stream is not None:
                try:
                    self._stream.synchronize()
                except Exception:
                    pass
            self._closed = True
            self._io_binding = None
            self._async_run_options = None
            self._static_in = None
            self._static_w = None
            self._static_out = None


class UltraMaxSlotPool:
    """Bounded per-session slot cache guaranteeing leak-free teardown on unload."""

    def __init__(self, max_slots: int = 4) -> None:
        self._max_slots = max(1, int(max_slots))
        self._lock = threading.Lock()
        self._slots: Dict[Tuple[int, Tuple[int, ...]], UltraMaxCudaSlot] = {}

    def get_or_create(
        self,
        session: Any,
        device_id: int = 0,
        input_shape: Tuple[int, ...] = (1, 3, 512, 512),
        output_shape: Tuple[int, ...] = (1, 3, 512, 512),
        use_user_stream: bool = False,
        cuda_stream: Any = None,
        enable_cuda_graph: bool = True,
    ) -> UltraMaxCudaSlot:
        key = (id(session), tuple(input_shape))
        with self._lock:
            slot = self._slots.get(key)
            if slot is not None:
                if slot._session is session and not slot._closed:
                    return slot
                self._slots.pop(key).close()
            if len(self._slots) >= self._max_slots:
                oldest_key = next(iter(self._slots))
                self._slots.pop(oldest_key).close()
            slot = UltraMaxCudaSlot(
                session=session,
                device_id=device_id,
                input_shape=input_shape,
                output_shape=output_shape,
                use_user_stream=use_user_stream,
                cuda_stream=cuda_stream,
                enable_cuda_graph=enable_cuda_graph,
            )
            self._slots[key] = slot
            return slot

    def close_all(self) -> None:
        with self._lock:
            for slot in self._slots.values():
                slot.close()
            self._slots.clear()
