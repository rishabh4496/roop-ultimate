"""Retarget the fixed-size NeuFlow v2 ONNX export (768x432, 1 coarse + 8 fine iterations) to another size and
fewer fine iterations. Only shape-dependent constants change; no weight is touched.

The fine loop is `iters` unrolled copies of corr/refine/Add; the upsample reads the flow after the last one kept.
"""
from __future__ import annotations

import hashlib
import os
import threading

import numpy as np

_lock = threading.Lock()
_verified_targets: dict[tuple, str] = {}
_FINE = 8
_F32 = np.float32


def _grid(a: int, b: int) -> np.ndarray:
    """(1, 2, a, b): channel 0 is the column (x), channel 1 the row (y); upstream utils.coords_grid."""
    ys, xs = np.meshgrid(np.arange(a, dtype=_F32), np.arange(b, dtype=_F32), indexing='ij')
    return np.stack([xs, ys])[None]


def _size_tensors(H: int, W: int) -> dict[str, np.ndarray]:
    """Every initializer whose value or shape depends on the frame size, keyed by its name in the export."""
    h, w, H8, W8 = H // 16, W // 16, H // 8, W // 8
    N, N8 = h * w, H8 * W8
    xy = np.linspace(-4, 4, 9, dtype=_F32)
    delta = np.stack(np.meshgrid(xy, xy, indexing='ij'), -1).astype(_F32)   # corr offsets (9, 9, 2)
    ys, xs = np.meshgrid(np.arange(h, dtype=_F32), np.arange(w, dtype=_F32), indexing='ij')
    pos = np.repeat(np.stack([ys - h / 2, xs - w / 2])[None].astype(_F32), 2, axis=0)  # backbone pos_s16, batch 2
    i64 = lambda *v: np.array(v, dtype=np.int64)  # noqa: E731
    return {
        '/backbone/Constant_output_0': pos,
        '/Constant_27_output_0': _grid(h, w).reshape(1, 2, N).transpose(0, 2, 1).copy(),
        '/Constant_29_output_0': _grid(h, w),
        '/Constant_37_output_0': np.tile(delta, (N, 1, 1, 1)),
        '/Constant_59_output_0': _grid(H8, W8),
        '/Constant_62_output_0': np.tile(delta, (N8, 1, 1, 1)),
        '/refine_s16/Constant_output_0': np.zeros((1, 64, h, w), _F32),
        '/refine_s16/Constant_1_output_0': np.full((1, 1, h, w), 4.0, _F32),
        '/refine_s8/Constant_output_0': np.zeros((1, 64, H8, W8), _F32),
        '/refine_s8/Constant_1_output_0': np.full((1, 1, H8, W8), 4.0, _F32),
        '/cross_attn_s16/Constant_16_output_0': i64(2, h, w, 192),
        '/Constant_28_output_0': i64(1, h, w, 2),
        '/Constant_30_output_0': i64(1, 128, N),
        '/Constant_32_output_0': i64(N, 1, h, w),
        '/Constant_35_output_0': i64(N, 1, 1, 2),
        '/Constant_44_output_0': i64(1, h, w, -1),
        '/Constant_54_output_0': i64(1, 128, N8),
        '/Constant_56_output_0': i64(N8, 1, H8, W8),
        '/Constant_60_output_0': i64(N8, 1, 1, 2),
        '/Constant_69_output_0': i64(1, H8, W8, -1),
        '/Constant_39_output_0': np.array(w - 1, _F32),
        '/Constant_42_output_0': np.array(h - 1, _F32),
        '/Constant_64_output_0': np.array(W8 - 1, _F32),
        '/Constant_67_output_0': np.array(H8 - 1, _F32),
        '/upsample_s8/Constant_output_0': i64(1, 1, 9, 8, 8, H8, W8),
        '/upsample_s8/Constant_22_output_0': i64(1, 2, 9, 1, 1, H8, W8),
        '/upsample_s8/Constant_23_output_0': i64(1, 2, H, W),
        '/upsample_s8/Add_1_output_0': np.arange(3, dtype=np.int64)[:, None] + np.arange(H8, dtype=np.int64)[None],
        '/upsample_s8/Add_3_output_0': np.arange(3, dtype=np.int64)[:, None] + np.arange(W8, dtype=np.int64)[None],
    }


def _check_size(W, H) -> None:
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in (W, H)):
        raise ValueError("width and height must be integers")
    if W <= 0 or H <= 0 or W % 16 or H % 16:
        raise ValueError(f"{W}x{H} is not a positive multiple of 16 in both directions")


def _flow_chain(g) -> list[str]:
    """Output names of the flow after each fine iteration, [F0 .. F8]: F0 = Mul_8, Fk = Add(F(k-1), delta)."""
    prod = {o: n for n in g.node for o in n.output}
    up = [n for n in g.node if n.name in ('/upsample_s8/Concat', '/upsample_s8/Pad')]
    if len(up) != 2 or up[0].input[0] != up[1].input[0]:
        raise ValueError("graph is not the NeuFlow v2 export: upsample inputs not found")
    cur = up[0].input[0]
    chain = [cur]
    for _ in range(_FINE):
        node = prod.get(cur)
        if node is None or node.op_type != 'Add' or len(node.input) != 2:
            raise ValueError("graph is not the NeuFlow v2 export: fine iteration not found")
        srcs = [prod.get(x) for x in node.input]
        is_delta = [p is not None and p.op_type == 'Slice' and prod.get(p.input[0]) is not None
                    and prod[p.input[0]].op_type == 'Conv' for p in srcs]
        if is_delta.count(True) != 1:
            raise ValueError("graph is not the NeuFlow v2 export: flow update not found")
        cur = node.input[is_delta.index(False)]
        chain.append(cur)
    base = prod.get(cur)
    if base is None or base.op_type != 'Mul' or base.name != '/Mul_8':
        raise ValueError("graph is not the NeuFlow v2 export: coarse-to-fine flow not found")
    return chain[::-1]


def retarget(model, width: int, height: int, iters: int):
    """A new ModelProto at width x height with `iters` fine iterations; ValueError, never a half-converted graph."""
    import onnx
    from onnx import numpy_helper

    _check_size(width, height)
    if not isinstance(iters, (int, np.integer)) or isinstance(iters, bool) or not 1 <= iters <= _FINE:
        raise ValueError(f"iters must be an integer 1..{_FINE}, got {iters!r}")
    g0 = model.graph
    names = [i.name for i in g0.input if i.name not in {x.name for x in g0.initializer}]
    dims = [d.dim_value for d in g0.input[0].type.tensor_type.shape.dim]
    out = [d.dim_value for d in g0.output[0].type.tensor_type.shape.dim]
    if (names != ['input1', 'input2'] or len(dims) != 4 or dims[:2] != [1, 3] or out[:2] != [1, 2]
            or out[2:] != dims[2:]):
        raise ValueError("graph is not the NeuFlow v2 export: input or output shape not found")
    H0, W0 = dims[2], dims[3]
    _check_size(W0, H0)
    init = {t.name: t for t in g0.initializer}
    src = _size_tensors(H0, W0)
    for name, arr in src.items():
        t = init.get(name)
        if t is None:
            raise ValueError(f"graph is not the NeuFlow v2 export: missing {name}")
        got = numpy_helper.to_array(t)
        same = (got.shape == arr.shape and got.dtype == arr.dtype
                and (np.array_equal(got, arr) if arr.dtype.kind == 'i' else np.allclose(got, arr)))
        if not same:
            raise ValueError(f"formula does not reproduce {name} at {W0}x{H0}")
    chain = _flow_chain(g0)
    if len(chain) != _FINE + 1:
        raise ValueError("graph is not the NeuFlow v2 export: fine iteration count differs")

    m = type(model)()
    m.CopyFrom(model)  # the input model is never modified
    g = m.graph
    new = _size_tensors(height, width)
    for i, t in enumerate(g.initializer):
        if t.name in new:
            g.initializer[i].CopyFrom(numpy_helper.from_array(new[t.name], t.name))
    keep_flow = chain[iters]
    if iters < _FINE:
        for n in g.node:
            for j, x in enumerate(n.input):
                if x == chain[_FINE]:
                    n.input[j] = keep_flow
    needed = {o.name for o in g.output}
    kept = []
    for n in reversed(list(g.node)):
        if any(o in needed for o in n.output):
            kept.append(n)
            needed.update(n.input)
    del g.node[:]
    g.node.extend(reversed(kept))
    used = needed | {o.name for o in g.output}
    drop = [i for i, t in enumerate(g.initializer) if t.name not in used]
    for i in reversed(drop):
        del g.initializer[i]
    for io in (g.input[0], g.input[1]):
        io.type.tensor_type.shape.dim[2].dim_value = height
        io.type.tensor_type.shape.dim[3].dim_value = width
    out_dims = g.output[0].type.tensor_type.shape.dim
    out_dims[2].dim_value, out_dims[3].dim_value = height, width
    del g.value_info[:]
    try:
        import onnx.checker
        onnx.checker.check_model(m)
        m = onnx.shape_inference.infer_shapes(m)
    except onnx.checker.ValidationError as exc:
        raise ValueError(f"retargeted graph is invalid: {exc}") from exc
    od = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    if od != [1, 2, height, width]:
        raise ValueError(f"retargeted output shape is {od}")
    return m


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure(source_path: str, width: int, height: int, iters: int) -> str:
    """Path of the retargeted copy in <source dir>/neuflow_v2/, built once; rebuilt when missing, corrupted or stale."""
    import onnx

    _check_size(width, height)
    src = os.path.abspath(source_path)
    target = os.path.join(os.path.dirname(src), 'neuflow_v2', f'neuflow_v2_mixed_{width}x{height}_i{iters}.onnx')
    source_sha = _sha256_file(src)
    key = (src, source_sha, width, height, iters)
    with _lock:
        pinned = _verified_targets.get(key)
        if pinned and os.path.isfile(target) and pinned == _sha256_file(target):
            return target
        model = onnx.load(src)
        if _sha256_file(src) != source_sha:
            raise RuntimeError(f'{src} changed while it was read')
        out = retarget(model, width, height, iters)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f'{target}.{os.getpid()}.tmp'
        onnx.save(out, tmp)
        digest = _sha256_file(tmp)
        if os.path.isfile(target) and _sha256_file(target) == digest:
            os.unlink(tmp)
        else:
            os.replace(tmp, target)
        if _sha256_file(target) != digest:
            raise RuntimeError(f'{target} changed after it was written')
        _verified_targets[key] = digest
        return target
