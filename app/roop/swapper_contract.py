"""Stage 3: one typed contract per swap network.

`FaceSwapInsightFace.SWAP_MODELS` already carries what each net needs (size, template, mean/std, output
de-normalisation, identity projection). This module turns a table entry into a frozen, explicit contract and
checks it, so the facts that used to be implicit become named and testable:

* **template** is a canonical name. The table's ``'arcface'`` resolves to ``'arcface_128'`` or
  ``'arcface_112'`` by exactly the branch `face_util.swap_template_points` takes for that size, so a contract
  never changes a crop (``tests``: bit-identical points for every shipped size).
* **colour order and layout**: every table model is fed RGB NCHW by `procmgr_tiling.to_blob`; `.dfm` models
  (`processors/frame/dfm_swapper.py`) are BGR NHWC and say so here.
* **input / output range** are named ranges, derived from mean/std and ``denormalize``.

`audit_table()` returns every inconsistency it finds; the shipped table must return none
(`app/tests/test_stage3_swapper_contract.py`). `check_graph()` compares a contract with the ONNX graph
actually loaded. Whether the declared normalisation is the one a net was trained on is an empirical question;
`tools/stage3_swapper_contract_audit.py` answers it by self-swap reconstruction on real crops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: Canonical alignment templates a contract may name.
CANONICAL_TEMPLATES = frozenset({
    "arcface_112", "arcface_128", "arcface_112_v1", "arcface_112_v2",
    "mtcnn_512", "ffhq_512", "ffhq_256",
})
IDENTITY_MODES = frozenset({
    "normed", "normed_emap", "converted_raw", "converted_norm", "cscs_dual", "image", "none",
})
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def canonical_template(template: str, size: int) -> str:
    """The explicit template name for a table entry's template at this crop size.

    ``'arcface'`` follows `swap_template_points` branch by branch (``% 112`` first, then ``% 128``, then ``% 512``
    which is a multiple of 128, then the unshifted fallback), so the result reproduces the legacy crop.
    """
    t = str(template or "arcface")
    if t != "arcface":
        return t
    size = int(size)
    if size % 112 == 0:
        return "arcface_112"
    if size % 128 == 0:
        return "arcface_128"
    return "arcface_112"          # legacy generic fallback: unshifted 112 template scaled


def input_range_of(mean: Sequence[float], std: Sequence[float]) -> str:
    mean, std = tuple(round(float(v), 6) for v in mean), tuple(round(float(v), 6) for v in std)
    if mean == (0.0, 0.0, 0.0) and std == (1.0, 1.0, 1.0):
        return "[0,1]"
    if mean == (0.5, 0.5, 0.5) and std == (0.5, 0.5, 0.5):
        return "[-1,1]"
    if mean == _IMAGENET_MEAN and std == _IMAGENET_STD:
        return "imagenet"
    return "custom"


@dataclass(frozen=True)
class SwapperContract:
    key: str
    file: str
    input_size: int
    template: str                 # canonical name, CANONICAL_TEMPLATES
    table_template: str           # what SWAP_MODELS says ('arcface' stays 'arcface' there)
    layout: str                   # 'NCHW' | 'NHWC'
    color_order: str              # 'RGB' | 'BGR'
    input_range: str              # '[0,1]' | '[-1,1]' | 'imagenet' | 'custom'
    output_range: str             # '[0,1]' | '[-1,1]'
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    denormalize: bool
    identity: str                 # IDENTITY_MODES
    secondary: Optional[str] = None
    batch_capable: bool = True
    extras: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "key", "file", "input_size", "template", "table_template", "layout", "color_order",
            "input_range", "output_range", "denormalize", "identity", "secondary", "batch_capable")}


def contract_for(key: str, spec: Mapping[str, Any]) -> SwapperContract:
    size = int(spec["output_size"])
    mean = tuple(float(v) for v in spec.get("mean", (0.0, 0.0, 0.0)))
    std = tuple(float(v) for v in spec.get("standard_deviation", (1.0, 1.0, 1.0)))
    table_template = str(spec.get("template", "arcface"))
    return SwapperContract(
        key=str(key), file=str(spec.get("file", "")), input_size=size,
        template=canonical_template(table_template, size), table_template=table_template,
        layout=str(spec.get("layout", "NCHW")), color_order=str(spec.get("color_order", "RGB")),
        input_range=input_range_of(mean, std),
        output_range="[-1,1]" if spec.get("denormalize") else "[0,1]",
        mean=mean, std=std, denormalize=bool(spec.get("denormalize", False)),
        identity=str(spec.get("embedding", "normed_emap")), secondary=spec.get("secondary"),
        batch_capable=bool(spec.get("batch_capable", True)),
        extras={k: spec[k] for k in ("converter_file", "source_crop_key", "verify_tol") if k in spec},
    )


def audit_contract(c: SwapperContract, table: Optional[Mapping[str, Mapping[str, Any]]] = None) -> List[str]:
    """Problems with one contract. Empty means consistent."""
    p = []
    if c.template.partition("@")[0] not in CANONICAL_TEMPLATES:
        p.append(f"{c.key}: unknown template {c.template!r}")
    if c.table_template == "arcface" and c.input_size % 128 and c.input_size % 112:
        p.append(f"{c.key}: 'arcface' at {c.input_size} px takes the unshifted fallback; name the template")
    if c.table_template == "arcface" and c.template == "arcface_112" and c.input_size % 128 == 0:
        p.append(f"{c.key}: {c.input_size} px divides 112 and 128; 'arcface' resolves to the unshifted 112 template")
    if c.identity not in IDENTITY_MODES:
        p.append(f"{c.key}: unknown identity mode {c.identity!r}")
    if c.input_range == "custom":
        p.append(f"{c.key}: mean/std {c.mean}/{c.std} is not a known range")
    if c.denormalize and c.input_range != "[-1,1]":
        # Output de-normalisation is (x+1)/2: only meaningful for a net whose output is [-1,1]. Every shipped
        # [-1,1]-output net also takes [-1,1] input; a mismatch is a table typo until measured otherwise.
        p.append(f"{c.key}: de-normalised [-1,1] output but {c.input_range} input")
    if c.layout not in ("NCHW", "NHWC") or c.color_order not in ("RGB", "BGR"):
        p.append(f"{c.key}: layout/colour {c.layout}/{c.color_order}")
    if c.identity.startswith("converted") and "converter_file" not in c.extras:
        p.append(f"{c.key}: {c.identity} identity without a converter")
    if c.identity == "image" and "source_crop_key" not in c.extras:
        p.append(f"{c.key}: image-source model without a source_crop_key")
    if c.secondary is not None and table is not None:
        if c.secondary not in table:
            p.append(f"{c.key}: secondary {c.secondary!r} not in the table")
        else:
            s = contract_for(c.secondary, table[c.secondary])
            if s.input_size != c.input_size:
                p.append(f"{c.key}: secondary {s.key} is {s.input_size} px, primary {c.input_size} px")
    return p


def audit_table(table: Mapping[str, Mapping[str, Any]]) -> List[str]:
    out = []
    for key, spec in table.items():
        out.extend(audit_contract(contract_for(key, spec), table))
    # Two keys naming one file must agree on everything that shapes the input and output.
    by_file: Dict[str, SwapperContract] = {}
    for key, spec in table.items():
        c = contract_for(key, spec)
        prev = by_file.setdefault(c.file, c)
        if prev is not c:
            for f in ("input_size", "template", "input_range", "output_range", "identity", "layout", "color_order"):
                if getattr(prev, f) != getattr(c, f):
                    out.append(f"{prev.key} and {c.key} load {c.file} with different {f}")
    return out


def check_graph(c: SwapperContract, inputs: Sequence[Tuple[str, Sequence[Any]]],
                outputs: Sequence[Tuple[str, Sequence[Any]]]) -> List[str]:
    """Compare a contract with an ONNX graph's (name, shape) inputs and outputs. Symbolic dims pass."""
    p = []
    images = [(n, s) for n, s in inputs if len(s) == 4]
    if not images:
        return [f"{c.key}: graph has no rank-4 image input"]
    _, shape = images[0] if c.identity != "image" else next(
        ((n, s) for n, s in images if n == "target"), images[0])
    if c.layout == "NCHW":
        chan, spatial = shape[1], shape[2:4]
    else:
        chan, spatial = shape[3], shape[1:3]
    if isinstance(chan, int) and chan != 3:
        p.append(f"{c.key}: image input has {chan} channels for layout {c.layout}")
    for d in spatial:
        if isinstance(d, int) and d > 0 and d != c.input_size:
            p.append(f"{c.key}: graph image input is {d} px, contract {c.input_size}")
    if c.identity in ("normed", "normed_emap", "converted_raw", "converted_norm", "cscs_dual"):
        if not any(len(s) == 2 for _, s in inputs):
            p.append(f"{c.key}: {c.identity} identity but no rank-2 identity input")
    if not outputs:
        p.append(f"{c.key}: graph has no outputs")
    return p


# ── swap_model flag -> SWAP_MODELS key ───────────────────────────────────────
# File-style names (config.yaml, UI payloads, CLI and bench harnesses) that are not table keys themselves.
SWAP_MODEL_ALIASES = {
    "hififace_256": "hififace", "hififace_unofficial_256": "hififace",
    "hyperswap_1a_256": "hyperswap", "hyperswap_1a": "hyperswap",
    "hyperswap_1b_256": "hyperswap_1b", "hyperswap_1c_256": "hyperswap_1c",
    "hyperswap_512": "hyperswap_1a_512", "hyperswap_512_1a": "hyperswap_1a_512",
    "hyperswap_512_1b": "hyperswap_1b_512", "hyperswap_512_1c": "hyperswap_1c_512",
    "alphaface_256": "alpha_256", "alpha": "alpha_256",
}
_KEYS = frozenset(SWAP_MODEL_ALIASES.values()) | {"reswapper", "reswapper_128", "reswapper_256"}


def canonical_swap_model(name):
    """An alias (any case) -> its SWAP_MODELS key; anything else, None and '' included, unchanged."""
    if not isinstance(name, str):
        return name
    norm = name.strip().lower()
    return SWAP_MODEL_ALIASES.get(norm, norm if norm in _KEYS else name)


def resolve_swap_model_key(name, known) -> str:
    """The SWAP_MODELS key a `swap_model` flag loads; inswapper when unknown."""
    if isinstance(name, str) and name in known:
        return name
    key = canonical_swap_model(name)
    return key if isinstance(key, str) and key in known else "inswapper"
