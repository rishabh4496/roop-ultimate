# Pillar P0 closure re-check, 2026-12-21 (current evidence; receipts and ledger NOT rewritten)

The P0A-P0D receipts are hash-bound history. They were PASS_WITH_LIMITS mainly because torch, uvicorn and node deps were absent. Those are present now, so the same commands were re-run. Logs are in logs/final2/.

| Old limit | Command | Result now | Log (sha256 prefix) |
|---|---|---|---|
| P0A/P0B app collection: 161 errors | cd app; pytest --collect-only -q | exit 0, 8879 collected | p0-app-collect.log 380962157d528d83 |
| P0D API-access: uvicorn missing | pytest app/tests/test_api_access.py | 37 passed, 1 skipped | p0-api-access.log 2e9a953caedd1038 |
| P0D legacy import: torch missing | pytest tests/test_core_import_surface.py | 6 passed | p0-legacy-import.log b2a209b8fa9d868b |
| P0B/P0D root typecheck | npm run typecheck | exit 0 | p0-root-typecheck.log 7a8a4296e9784e62 |
| P0B/P0D v2 lint | npm --prefix react-ui-v2 run lint | exit 0 | p0-v2-lint.log 362370fb9e2f37dc |
| P0B/P0D v2 build | npm --prefix react-ui-v2 run build | exit 0 | p0-v2-build.log 993d58a2fd5360de |
| P0B/P0D v2 offline | npm --prefix react-ui-v2 run verify:offline | exit 0 | p0-v2-offline.log abc1082b71479b15 |
| Full non-GPU suite | pytest -m "not gpu" | 9777 passed, 0 failed | full-suite-not-gpu-r5.log |

## Still open in P0 (cannot be closed locally)
- P0C.QUALITY-METRICS (UNVERIFIED): needs an authorized real-media regression benchmark. The worktree has no admitted buffalo_l bundle, so the benchmark cannot run.
- P0C.RUNTIME-LIMITATIONS: collection part is closed above; the benchmark part needs the same weights.
- P0D clean-install: needs a clean host.
- GPU suite r1 (logs/final2/gpu-suite-r1.log): 301 passed, 33 failed, 62 errors, 62 skipped. Causes: PyAV missing (31), private fixture app/facesets/anushree.png absent from the worktree (22), model weights absent from the worktree app/models (rest), kornia missing. One real bug found and fixed: TrajectoryCache.build left every pose NaN (now solved with head_pose_from_kps).
