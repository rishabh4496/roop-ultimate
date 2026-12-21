# P1C independent review (after writer fixes)

- Reviewer: P1CReviewer_20261220_fixed
- Writer: claude-p1c-writer
- Decision: **PASS_WITH_LIMITS**
- The earlier FAIL record (`P1C-independent-review-20261220.json/.md`) is unchanged.

## Commands (worktree root, app venv via run_pytest.py)

1. `run_pytest.py app/tests/test_p1c_review_fixes.py app/tests/test_p1c_offline_bootstrap.py app/tests/test_install_state.py app/tests/test_golden_clean_install.py app/tests/test_fresh_install_tensorrt.py app/tests/test_standalone_install.py -q -p no:cacheprovider`: **39 passed, 2 skipped, exit 0.**
2. `python -m compileall -q app/roop face_engine`: **exit 0.**
3. Bundle evidence: `portable/wheels/bundle.json` lists 185 files (140 `wheels/`, 2 `vendor/`, 43 `ui/`). Log `docs/audits/2027-v5/evidence/logs/P1C-portable-windows-20261220T180052Z.log` ends with `setup complete` (exit 0 per the writer).

No download, bundle build or `run.bat` run was done by the reviewer.

## SHA-256 of reviewed files

See the `scope` field of the JSON record (sha256sum of 12 files).

## Per-finding verdicts (the nine blocked items of the FAIL record)

| # | Item | Verdict | Evidence |
|---|------|---------|----------|
| 4 | FFmpeg early return skips ffprobe / smoke | resolved (limit: smoke is `-version`, not codec encode/decode) | bootstrap.py:452-469, :493-495 |
| 5 | Floating / unverified FFmpeg downloads | carried (macOS evermeet pins TOFU, no published digest); override/latest closed | bootstrap.py:339-341, :464-478, :74-77 |
| 6 | Launchers ignore bundle offline default | resolved | run.bat:36-52, :67-68; run.sh:59-79, :90-91 |
| 7 | V2 dist not in offline inventory | resolved | bootstrap.py:181-198, :504-512; bundle.json 43 `ui/` entries |
| 8 | Normal Start network reach / no install-failure break | carried (break added; npm repair when vite missing and unconditional numpy step remain) | start_react.js:43-53, :80-90, :110-119 |
| 9 | Completion manifest absolute local paths | resolved (runtime/runtime-verification.json still holds them; local only) | install_state.py:276-281, :314-316 |
| 10 | Bundle mixes extra index | carried | bootstrap.py:603-607, :619-624 |
| 11 | No hash-locked closure / SBOM | carried | app/requirements.txt; bootstrap.py:296-306 |
| 12 | Manifest key-presence validation | partly resolved: installer_version now checked; repository_commit not compared | install_state.py:146-158 |

Resolved from the first record and still holding: npm legacy-peer-deps fallback removed; offline install uses `--no-index`; archive extraction safe; backend_manager 7 GiB TRT floor / RTX 3060 not admitted per AGENTS.md:84.

## Carried limits (owner: P1C independent review; target_stage: P8G)

- macOS FFmpeg pins are trust-on-first-download (no published digest).
- Start still runs an unguarded `npm ci` repair when vite is missing, and an unconditional `uv pip install numpy==1.26.4` without a break.
- `--extra-index-url https://pypi.org/simple` still added next to each group index in the bundle build.
- No hash-locked closure and no SBOM.
- `repository_commit` not compared with HEAD on readiness.

## Decision rationale

All must-fix blockers from the FAIL record are either resolved or carried by an explicit owner-accepted limit. The carried items are the ones the coordinator listed as acceptable limits. The P1C FAIL record is kept, so the history is visible. P1C stage closure still depends on the owner's acceptance of these carried items and a P8G target.
