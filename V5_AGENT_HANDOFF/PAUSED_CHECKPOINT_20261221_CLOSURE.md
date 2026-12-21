# Paused checkpoint 2026-12-21 (closure pass) - CURRENT AUTHORITY
Supersedes PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md and _P7D.md. Paused by the owner mid-task.

## Facts (read from live files this session)
- Worktree `.worktrees/feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, ~958 dirty/untracked entries, nothing committed or pushed.
- Ledger: valid=true, 0 errors, 296 warnings, 42/42 bound, next_stage=null. Manifest `--check` and `--check-working-tree`: exit 0.
- Shipping: BLOCKED / UNVERIFIED. 0 STRICT_FREE models. No GPU soak / real-media / clean-host / publisher-trust evidence.

## Test state
- Last fully green non-GPU run: r5, 9,777 passed, 0 failed (before P1-P7 edits).
- r6 (after P1-P7 edits): 9 failed, 11 errors. Causes: model files newly present hit the rights gate (reported as skips now) and 3 new test modules lacked `load_tests` (added). The 9 affected files were re-run: 88 passed, 20 skipped.
- r7: CRASH, exit 139 (access violation) at ~12% in test_detect_cost.py (passes alone).
- r8: CRASHED again, exit 139 (Windows access violation) at ~72%, inside an ast.walk in app/tests/test_swap_identity_isolation.py::recognition_references (a pure-AST helper). r7 crashed at ~12% in test_detect_cost.py. Different locations both times, both inside pure-Python ast code, no test failures logged before either: this looks like native memory corruption from an earlier test or library, not those tests. r6 (before the last edits) completed. UNTESTED hypotheses, in cheapest-first order: (1) my collection-time `_bundle_usable()` in tests/test_benchmark_runner.py and tests/test_stage0_benchmark.py hashes a model and imports roop.model_integrity at import; make it lazy or revert it and re-run; (2) the new real-ffmpeg test in app/tests/test_finalize_output.py; (3) newly present model files (hard links) making earlier tests load real ONNX sessions - bisect by running the first N test files with `pytest <files>`; (4) low free RAM (check Task Manager before the run).
- GPU: last runs r3: 352 passed, 7 failed, 94 errors, 64 skipped (before the conftest skip hook and conditional_download fix); not re-run since.

## What this pass did
See `PILLAR_CLOSURE_P0.md`, `PILLAR_CLOSURE_P1.md`, `PILLAR_CLOSURE_P2_P7.md` and the top of `CODE_CHANGES.md`.

## What to do next
`NEXT_AGENT_PROMPT.md` (paste-ready). First action: settle the full non-GPU suite.
