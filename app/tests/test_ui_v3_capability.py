"""Capability, boundary, and design-token isolation gates for React UI 3.0.

Walks the static AND dynamic import graph starting at react-ui-v3/src/main.tsx
(resolving @engine, @state, @viewport, @motion3d, @desktop, explicit extensions,
and directory index files). Fails on any unresolvable relative import.

Checks:
  * zero imported files under react-ui-v2/;
  * zero .jsx / .tsx / .css files imported from react-ui/src (logic only);
  * zero V1_LOOK tokens (reused from test_default_client_capability);
  * zero V2_LOOK signature tokens derived from react-ui-v2/src/styles;
  * every required route (REQUIRED_ROUTES + V2_MUST_HAVE + timeline/provenance
    additions) appears in CODE (never only in comments) of a reachable file.
"""

from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from test_default_client_capability import (  # noqa: E402
    REQUIRED_ROUTES,
    V1_LOOK,
    V2_MUST_HAVE,
)

ROOT = os.path.dirname(os.path.dirname(HERE))

V3_EXTRA_ROUTES = {
    "/api/timeline/catalog": "catalog active face timecodes for timeline",
    "/api/timeline/import_edl": "import an EDL cut list",
    "/api/timeline/import_otio": "import an OpenTimelineIO timeline",
    "/api/provenance/verify": "verify an output's provenance receipt",
    "/api/provenance/receipt": "read the provenance signing receipt status",
    # UI 2.0 workflows the first V3 gate did not name, so V3 shipped without them.
    "/api/extras/apply": "resize, crop, turn and re-sound a file",
    "/api/extras/frame_ops": "list the engine's picture tools",
    "/api/extras/enhance": "run a picture tool over a file",
    "/api/facemgr/radar": "show which directions a faceset covers",
    "/api/facemgr/auto_prune": "remove blurry and repeated faces",
    "/api/facemgr/morph/candidates": "list the identities a blend can use",
    "/api/facemgr/morph/blend": "measure a blend",
    "/api/facemgr/morph/preview": "try a blend in the Studio",
    "/api/facemgr/morph/save": "save a blend to the library",
    "/api/trajectory/pose": "show the head angles of the running render",
    "/api/runtime/state": "show the engine's own report",
}

ALL_REQUIRED_ROUTES = {**REQUIRED_ROUTES, **V2_MUST_HAVE, **V3_EXTRA_ROUTES}

# Derived from react-ui-v2/src/styles (app.css, layout.css, shell.css).
# Geist and JetBrains Mono are deliberately allowed (both UIs share them by decision).
V2_LOOK = (
    r"(?<![a-zA-Z0-9_-])lay-[a-z0-9_-]+",
    r"(?<![a-zA-Z0-9_-])sh-[a-z0-9_-]+",
    r"(?<![a-zA-Z0-9_-])v2-[a-z0-9_-]+",
    r"(?<![a-zA-Z0-9_-])brand-mark(?![a-zA-Z0-9_-])",
    r"(?<![a-zA-Z0-9_-])topbar(?![a-zA-Z0-9_-])",
    r"(?<![a-zA-Z0-9_-])btn-ghost(?![a-zA-Z0-9_-])",
    r"(?<![a-zA-Z0-9_-])sunray(?![a-zA-Z0-9_-])",
    r"--ink-2(?![a-zA-Z0-9_-])",
    r"--rule-strong(?![a-zA-Z0-9_-])",
    r"--fg-dim(?![a-zA-Z0-9_-])",
    r"--fg-faint(?![a-zA-Z0-9_-])",
    r"--accent-2(?![a-zA-Z0-9_-])",
)

SOURCE_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".css")
RESOLVE_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".css", ".json")

_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:type\s+)?(?:[^'";{}]*?\s+from\s+|\{[^}]*\}\s+from\s+|\*\s*(?:as\s+\w+\s+)?from\s+)['"]([^'"]+)['"]"""
    r"""|import\s*\(\s*['"]([^'"]+)['"]\s*\)"""
    r"""|(?:^|[;\n])\s*import\s+['"]([^'"]+)['"]""",
    re.MULTILINE,
)

_ROUTE_RE = re.compile(r"""['"`](/api/[a-zA-Z0-9_/-]+)['"`]""")


def strip_js_comments(text: str) -> str:
    """Remove // and /* */ comments while preserving string, template, and regex literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    mode = "code"  # code | single | double | template | regex
    last_sig = ""
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if mode == "code":
            if ch == "/" and nxt == "/":
                while i < n and text[i] != "\n":
                    i += 1
                out.append("\n")
                continue
            if ch == "/" and nxt == "*":
                end = text.find("*/", i + 2)
                if end == -1:
                    break
                out.append(" ")
                i = end + 2
                continue
            if ch == "'":
                mode = "single"
                out.append(ch)
                i += 1
                continue
            if ch == '"':
                mode = "double"
                out.append(ch)
                i += 1
                continue
            if ch == "`":
                mode = "template"
                out.append(ch)
                i += 1
                continue
            if ch == "/" and (last_sig == "" or last_sig in "=(:,[!&|?;{}~+-*%^<>"):
                mode = "regex"
                out.append(ch)
                i += 1
                continue
            if not ch.isspace():
                last_sig = ch
            out.append(ch)
            i += 1
        elif mode in ("single", "double"):
            q = "'" if mode == "single" else '"'
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == q:
                mode = "code"
                last_sig = "s"
            i += 1
        elif mode == "template":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == "`":
                mode = "code"
                last_sig = "s"
            i += 1
        else:  # regex
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == "/":
                mode = "code"
                last_sig = "r"
            elif ch == "\n":
                mode = "code"
            i += 1
    return "".join(out)


def _aliases_for(root: str) -> dict[str, str]:
    v3_src = os.path.join(root, "react-ui-v3", "src")
    return {
        "@engine/": os.path.join(root, "react-ui", "src"),
        "@state/": os.path.join(v3_src, "state"),
        "@viewport/": os.path.join(v3_src, "viewport"),
        "@motion3d/": os.path.join(v3_src, "motion3d"),
        "@desktop/": os.path.join(v3_src, "desktop"),
    }


def _resolve_import(spec: str, here: str, root: str) -> str | None:
    """Resolve a static/dynamic import specifier. Raises FileNotFoundError for unresolvable relative imports."""
    clean = spec.split("?", 1)[0].split("#", 1)[0]
    aliases = _aliases_for(root)
    is_relative = clean.startswith(".")
    base = None
    if clean == "@schema":
        return os.path.join(root, "app", "settings.schema.json")
    for prefix, target in aliases.items():
        if clean.startswith(prefix):
            base = os.path.join(target, clean[len(prefix):])
            break
    if base is None:
        if is_relative:
            base = os.path.normpath(os.path.join(os.path.dirname(here), clean))
        else:
            return None  # npm package

    candidates = [base]
    for ext in RESOLVE_EXTS:
        candidates.append(base + ext)
    for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs"):
        candidates.append(os.path.join(base, "index" + ext))
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.normpath(cand)
    if is_relative:
        raise FileNotFoundError(f"Unresolvable relative import '{spec}' in {here}")
    return None


def walk_v3_imports(entry: str, root: str = ROOT) -> list[str]:
    """Return all files reachable from `entry` via static or dynamic imports (comments ignored)."""
    entry = os.path.normpath(entry)
    seen: set[str] = set()
    todo: list[str] = [entry]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        if not path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
            continue
        with open(path, encoding="utf-8") as fh:
            code = strip_js_comments(fh.read())
        for match in _IMPORT_RE.finditer(code):
            spec = next((g for g in match.groups() if g), None)
            if not spec:
                continue
            target = _resolve_import(spec, path, root)
            if target and target not in seen:
                todo.append(target)
    return sorted(seen)


def collect_routes_in_code(files: list[str]) -> set[str]:
    """Collect /api/... route strings from non-comment code across `files`."""
    found: set[str] = set()
    for path in files:
        if not path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
            continue
        with open(path, encoding="utf-8") as fh:
            code = strip_js_comments(fh.read())
        found.update(_ROUTE_RE.findall(code))
    return found


def find_look_hits(v3_root: str, patterns: tuple[str, ...], root_label: str = ROOT) -> list[str]:
    """Search index.html and src/**/*.{ts,tsx,js,jsx,css,html} for banned look tokens."""
    files: list[str] = []
    index_html = os.path.join(v3_root, "index.html")
    if os.path.isfile(index_html):
        files.append(index_html)
    src_dir = os.path.join(v3_root, "src")
    for base, _dirs, names in os.walk(src_dir):
        for name in names:
            if name.endswith((".js", ".jsx", ".ts", ".tsx", ".css", ".html")):
                files.append(os.path.join(base, name))
    hits: list[str] = []
    for path in sorted(files):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for token in patterns:
            if re.search(token, text, re.IGNORECASE):
                hits.append(f"{os.path.relpath(path, root_label)}: {token}")
    return hits


class WalkerSelfTests(unittest.TestCase):
    """Proves the import walker and route scanner work (and catch bad fixtures)."""

    def test_walker_follows_static_dynamic_alias_index_and_ignores_comments(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            v3_src = os.path.join(tmp, "react-ui-v3", "src")
            eng_src = os.path.join(tmp, "react-ui", "src")
            os.makedirs(os.path.join(v3_src, "state"), exist_ok=True)
            os.makedirs(os.path.join(v3_src, "pages"), exist_ok=True)
            os.makedirs(eng_src, exist_ok=True)

            entry = os.path.join(v3_src, "main.tsx")
            with open(entry, "w", encoding="utf-8") as fh:
                fh.write(
                    "// import './ghost';\n"
                    "/* '/api/commented/route' */\n"
                    "import { x } from '@state/store';\n"
                    "const Lazy = () => import('./pages');\n"
                    "export { Lazy };\n"
                )
            with open(os.path.join(v3_src, "state", "store.ts"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import { api } from '@engine/client.js';\n"
                    "export const x = api;\n"
                )
            with open(os.path.join(v3_src, "pages", "index.tsx"), "w", encoding="utf-8") as fh:
                fh.write("export const p = '/api/real/route';\n")
            with open(os.path.join(eng_src, "client.js"), "w", encoding="utf-8") as fh:
                fh.write("export const api = () => fetch('/api/engine/route');\n")

            files = walk_v3_imports(entry, root=tmp)
            rels = {os.path.relpath(p, tmp).replace("\\", "/") for p in files}
            self.assertEqual(
                rels,
                {
                    "react-ui-v3/src/main.tsx",
                    "react-ui-v3/src/state/store.ts",
                    "react-ui-v3/src/pages/index.tsx",
                    "react-ui/src/client.js",
                },
            )
            routes = collect_routes_in_code(files)
            self.assertIn("/api/real/route", routes)
            self.assertIn("/api/engine/route", routes)
            self.assertNotIn("/api/commented/route", routes)

    def test_walker_fails_on_unresolvable_relative_import(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            v3_src = os.path.join(tmp, "react-ui-v3", "src")
            os.makedirs(v3_src, exist_ok=True)
            entry = os.path.join(v3_src, "main.tsx")
            with open(entry, "w", encoding="utf-8") as fh:
                fh.write("import './does_not_exist';\n")
            with self.assertRaises(FileNotFoundError):
                walk_v3_imports(entry, root=tmp)


class UiV3CapabilityTests(unittest.TestCase):
    def _v3_reachable(self) -> list[str]:
        entry = os.path.join(ROOT, "react-ui-v3", "src", "main.tsx")
        self.assertTrue(os.path.isfile(entry), "react-ui-v3/src/main.tsx must exist")
        return walk_v3_imports(entry, root=ROOT)

    def test_v3_imports_nothing_from_v2(self):
        v2_dir = os.path.normcase(os.path.join(ROOT, "react-ui-v2")) + os.sep
        crossed = [
            os.path.relpath(p, ROOT)
            for p in self._v3_reachable()
            if os.path.normcase(p).startswith(v2_dir)
        ]
        self.assertEqual([], crossed, "react-ui-v3 must not import anything from react-ui-v2")

    def test_v3_imports_no_v1_visuals(self):
        eng_dir = os.path.normcase(os.path.join(ROOT, "react-ui", "src")) + os.sep
        visual = [
            os.path.relpath(p, ROOT)
            for p in self._v3_reachable()
            if os.path.normcase(p).startswith(eng_dir)
            and p.endswith((".jsx", ".tsx", ".css"))
        ]
        self.assertEqual([], visual, "react-ui-v3 must not import 1.0 .jsx/.tsx/.css files")

    def test_v3_carries_none_of_v1_or_v2_look(self):
        v3_root = os.path.join(ROOT, "react-ui-v3")
        v1_hits = find_look_hits(v3_root, V1_LOOK)
        v2_hits = find_look_hits(v3_root, V2_LOOK)
        self.assertEqual([], v1_hits, "react-ui-v3 carries React UI 1.0 look tokens")
        self.assertEqual([], v2_hits, "react-ui-v3 carries React UI 2.0 signature tokens")

    def test_v3_reaches_every_required_route(self):
        files = self._v3_reachable()
        found = collect_routes_in_code(files)
        missing = {r: why for r, why in ALL_REQUIRED_ROUTES.items() if r not in found}
        self.assertEqual(
            {},
            missing,
            "react-ui-v3 cannot reach required routes: "
            + "; ".join(f"{why} ({route})" for route, why in sorted(missing.items())),
        )


if __name__ == "__main__":
    unittest.main()
