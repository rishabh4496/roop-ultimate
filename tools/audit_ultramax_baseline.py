"""One-shot UltraMax codebase discovery & policy/entry-point auditor (Stage 1)."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = [
    "app",
    "face_engine",
    "roop_3d",
    "react-ui-v2/src",
    "react-ui/src",
    "react-ui/mock-server",
    "web_ui",
    "tests",
    "scripts",
    "tools",
    ".githooks",
]
EXTRA_ROOT_FILES = ["pinokio_batch_runner.py", "update_manifest.json", "pytest.ini", "conftest.py"]
# Git hooks carry no extension (.githooks/pre-commit), so EXTS alone would skip the whole directory.
EXTENSIONLESS_DIRS = {".githooks"}

PATTERNS = {
    "ultramax_core": re.compile(
        r"ultramax|codeformer|chroma_transfer|eye_protect|bind_output|io_binding",
        re.IGNORECASE,
    ),
    "cuda_graph_trt_tf32": re.compile(
        r"cuda_graph|trt_cuda_graph|user_compute_stream|gpu_graph_id|ROOP_TRT_FP16|ROOP_STAB_STREAMING|allow_tf32|tf32|affine_grid",
        re.IGNORECASE,
    ),
    "stabiliser_matte_lipsync": re.compile(
        r"stabilis|stabiliz|face_matte|enhancer_blend|enhancer_smooth|warpAffine|grid_sample|cuda.*paste|lip_?sync",
        re.IGNORECASE,
    ),
    "surfaces_config_controls": re.compile(
        r"recipe_matrix|distributed_render|start_legacy|default_config|update_manifest|render_policy|render_controls|render_slot",
        re.IGNORECASE,
    ),
}
EXTS = {".py", ".ts", ".tsx", ".js", ".yaml", ".yml", ".json"}
CONTRACTS = [
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "CUDA_EXECUTION_POLICY.md",
    "PRECISION_POLICY.md",
    "PERFORMANCE_BASELINE.md",
    "OPTIMIZATION_PLAN.md",
    "docs/ENV_FLAGS.md",
    "docs/BENCHMARKS.md",
    "docs/development/CONTRIBUTING.md",
    "docs/development/UPDATE_CONTRACT.md",
    "app/default_config.yaml",
    "app/tests/test_standalone_install.py",
    "app/tests/identity_algebra_bench.py",
    "scripts/verify_roop_keep.py",
]


def _extract_py_symbols(path: Path) -> List[Dict[str, Any]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except (SyntaxError, OSError):
        return []
    syms: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            syms.append(
                {
                    "kind": "class" if isinstance(node, ast.ClassDef) else "def",
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": getattr(node, "end_lineno", node.lineno),
                }
            )
    return sorted(syms, key=lambda s: s["lineno"])


def _enclosing_symbol(syms: List[Dict[str, Any]], lineno: int) -> str:
    owner = "<module>"
    for s in syms:
        if s["lineno"] <= lineno <= s["end_lineno"]:
            owner = f"{s['kind']} {s['name']}@{s['lineno']}"
    return owner


def scan_repo() -> Dict[str, Any]:
    contracts_status = {rel: (ROOT / rel).exists() for rel in CONTRACTS}
    anchors: Dict[str, List[Dict[str, Any]]] = {k: [] for k in PATTERNS}
    sym_cache: Dict[Path, List[Dict[str, Any]]] = {}

    files: List[Path] = []
    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if (
                not path.is_file()
                or "node_modules" in path.parts
                or "dist" in path.parts
                or "__pycache__" in path.parts
            ):
                continue
            if path.suffix in EXTS or (d in EXTENSIONLESS_DIRS and not path.suffix):
                files.append(path)
    # Explicit top-level files: read whatever their extension (pytest.ini is not in EXTS).
    files.extend(ROOT / rel for rel in EXTRA_ROOT_FILES if (ROOT / rel).is_file())

    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        for name, rx in PATTERNS.items():
            for idx, line in enumerate(lines, 1):
                if rx.search(line):
                    if path.suffix == ".py" and path not in sym_cache:
                        sym_cache[path] = _extract_py_symbols(path)
                    symbol = (
                        _enclosing_symbol(sym_cache[path], idx)
                        if path.suffix == ".py"
                        else "<non-py>"
                    )
                    anchors[name].append(
                        {
                            "file": rel,
                            "line": idx,
                            "symbol": symbol,
                            "snippet": line.strip()[:120],
                        }
                    )
    return {
        # Filled in by hand on the handoff, not by the scan.
        "package_root": "",
        "lipsync_order": "",
        "contracts_present": contracts_status,
        "anchor_counts": {k: len(v) for k, v in anchors.items()},
        "anchors": anchors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-handoff", type=str, default="")
    args = parser.parse_args()
    data = scan_repo()

    print("# Contract Files Present")
    for rel, ok in data["contracts_present"].items():
        print(f"  [{'OK' if ok else 'MISS'}] {rel}")
    for name, items in data["anchors"].items():
        print(f"\n## {name} ({len(items)} hits)")
        for item in items[:60]:
            print(f"  {item['file']}:{item['line']} [{item['symbol']}]: {item['snippet']}")
        if len(items) > 60:
            print(f"  ... ({len(items) - 60} more hits written to JSON)")

    if args.write_handoff:
        out_path = ROOT / args.write_handoff
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"\nWrote raw scan to {out_path}")


if __name__ == "__main__":
    main()
