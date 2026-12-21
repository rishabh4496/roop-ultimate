# Contributing: layout, tests, CI

Moved here from the README on 2026-09-22. The agent rule file for AI-assisted work is
[`../../AGENTS.md`](../../AGENTS.md).

## Repository layout

```
roop-ultimate/
├── app/                  application
│   ├── run.py            entry point; starts the FastAPI backend and core
│   ├── api.py            HTTP API the React UI talks to
│   ├── roop/             pipeline: detection, tracking, swap, mask, enhance, merge
│   ├── ui/               legacy Gradio interface (frozen)
│   ├── tests/            unit tests, benchmarks and measurement harnesses
│   └── config.yaml       live settings (per-machine, not tracked)
├── react-ui/             the React client (Vite)
├── install.js start.js update.js reset.js    Pinokio launcher scripts
├── scripts/              clean.js + cleanup.py (disk cleanup), fix_tensorrt.js, verify_roop_keep.py
├── tools/                gen_settings.py, gen_update_manifest.py, diagnose_trt.py, repair_venv_paths.py, acceptance harnesses
├── update_manifest.json  GENERATED update-compatibility manifest (tools/gen_update_manifest.py)
├── .githooks/pre-commit  regenerates update_manifest.json; enable with `git config core.hooksPath .githooks`
├── docs/                 BENCHMARKS.md, TROUBLESHOOTING.md, CHANGELOG.md, session logs, contracts
├── pinokio.js pinokio.json                   launcher UI and metadata
├── package.json package-lock.json           dev-only mock server + typecheck (npm)
├── conftest.py pytest.ini                    test configuration (pytest, gpu marker, light profile)
├── LICENSE               GNU AGPL-3.0
└── NOTICE.md             attribution, licence explanation, intended use
```

## Tests

**pytest is the test runner.** `pytest.ini` at the repository root configures
both trees (`app/tests/`, the application suite, and `tests/`, the repo-root
harnesses) with `--import-mode=importlib`, so same-named files in the two trees
cannot shadow each other. Do not use `unittest discover`: it silently drops the
pytest-style tests (they collect as `Ran 0 tests ... OK`).

Full suite, from the repository root (needs the GPU machine's venv; 8-20 min,
the `tests/` harnesses build TensorRT engines and render clips):

```powershell
# Windows (PowerShell)
app\env\Scripts\python.exe -m pytest
```

```bash
# Linux / macOS
app/env/bin/python -m pytest
```

Light profile -- no GPU, no model files, no torch/onnxruntime/OpenCV installed
(what CI runs; also a fast pre-commit check, ~20 s):

```powershell
# Windows (PowerShell)
$env:ROOP_TEST_LIGHT = "1"; python -m pytest -m "not gpu"
```

```bash
# Linux / macOS
ROOP_TEST_LIGHT=1 python -m pytest -m "not gpu"
```

With the profile on, `conftest.py` turns an import of a heavy package into a
*skip*, at module level or inside a test, so the summary's skipped count says
how much of the suite was not exercised (285 skipped + 51 `gpu`-deselected of ~1,480 on 2026-09-22). Tests
that need a CUDA device carry the `gpu` marker and are deselected by
`-m "not gpu"`. `app/requirements-ci.txt` is the light profile's package list.

CI (`.github/workflows/ci.yml`) runs on every push and pull request. It keeps
the legacy `react-ui` build/lint, root typecheck, Ubuntu and Windows light
Python suites, P1B admission checks, and generated-file checks. A separate
React UI V2 job installs root tooling and the V2 lockfile, then runs lint,
typecheck, generated API/accessibility checks, production build, offline and
render checks, and mock Playwright E2E.

### React UI V2 checks and E2E

Run these from the repository root and then `react-ui-v2/` using the Node
version declared in both package files. The order matters: V2's typecheck calls
the root TypeScript binary, and its mock Playwright server calls the root `tsx`
binary.

```powershell
npm ci --no-audit --no-fund
Push-Location react-ui-v2
npm ci --no-audit --no-fund
npx playwright install chromium  # first run on a machine without Playwright's browser cache
npm run lint
npm run typecheck
npm run types:check
npm run atier:check
npm run verify:atier
npm run build
npm run verify:offline
npm run test:render-checks
npm run test:e2e
Pop-Location
```

`npm run test:e2e` builds on the V2 production bundle and uses the local mock
API through Playwright. It checks UI/API contract behavior without a GPU or a
live app; it is not evidence that a real backend render, model, provider, or
device works. `.github/workflows/ci.yml` installs Chromium and its Linux
dependencies before this mock suite.

`npm run test:e2e:live` is a separate manual check against a running Roop
backend. It needs an idle qualified backend and disposable, authorized video,
person, and source fixtures; the suite renders outputs and changes queue state.
Do not run it against private owner media without authorization. It is not part
of CPU CI and must be recorded as `UNVERIFIED` until actually run on a qualified
host. Never report the mock suite as live backend or GPU evidence.

## Generated files: update_manifest.json

`update_manifest.json` is what `app/update_manager.py` evaluates before it
fast-forwards a user's install; a missing or stale one leaves every existing
user on the previous commit. It is generated, never edited by hand:

```
git config core.hooksPath .githooks     # once per clone
```

The hook re-renders it from the index on every commit and stages it. Without
the hook, run `python tools/gen_update_manifest.py` after staging any of
`app/requirements.txt`, `app/provision_runtime.py`, `app/update_manager.py`,
`app/update_health.py`, `torch.js`, `scripts/fix_tensorrt.js`, `update.js` or
the react-ui package files, and commit the result. CI and
`test_update_manifest_head.py` fail while HEAD's manifest is stale.
See `UPDATE_CONTRACT.md` for what the manifest binds to and why.

## Before changing settings or benchmarking

Benchmarks and measurement harnesses also live in `app/tests/` and are not part
of the unit-test run — for example `compare_enhancers_video.py` (renders a clip
once per enhancer and grades the results against the original footage) and
`bench_ultramax_vs_codeformer.py` (interleaved per-face timing).

Two things worth knowing before changing settings or benchmarking:

- **`app/settings.py` is the single source for a setting**: name and default in
  `Settings._load()`/`save()`, the panel label/section in `UI_SETTINGS`, the `ROOP_*`
  mapping in `ENV_SETTINGS`. Then `python tools/gen_settings.py` regenerates
  `app/settings.schema.json` and `react-ui/src/components/settingsCatalog.js`; commit
  both. `test_settings_schema.py` and CI's `gen_settings.py --check` fail while they are
  stale, and `test_bench_perf_env.py` rejects any hand-written `ROOP_*` export outside
  `settings.apply_env`. The panel's control itself is still hand-written JSX
  (`bind('x')` in `Settings.jsx`); `test_ui_settings_catalog.py` keeps it in step.
- A benchmark that does not state a setting inherits `roop.globals`' default,
  which is not what production runs. `tests/compare_enhancers_video.py` syncs
  from `config.yaml` and prints what it changed; prefer it over ad-hoc harnesses.

