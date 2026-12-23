# V5 readiness receipt (P7D, pre-optimization)

**Recorded:** 2026-12-23, branch `v5-p7d-readiness` (on top of `v5-p7c-update`).
**Verdict:** `PASS_WITH_LIMITS`. **This is not a release.** Final release sign-off happens in P8G. GPU qualification, live media, clean-machine install and update, and publisher trust are `UNVERIFIED`.

It replaces the 2026-12-21 receipt (git history, commit `1d1e851`; `P5D.json` and `P7D.json` pin that text).

## 1. Gate results on this PC

| Gate | Result |
|---|---|
| `python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE` | 10,389 passed, 1 failed, 78 skipped, 532 deselected (GPU), 2 xfailed, in one process. The failure is a Windows temporary-folder cleanup error (`WinError 145`) in `test_faceset_v2.py`; that file passes alone (48 passed) |
| P7D integration list, 6 files | 100 passed, 1 skipped (the machine does not allow directory symlinks) |
| `python -m compileall -q app face_engine` | exit 0 (static only) |
| `face_engine/tests -m "not gpu"` | 130 passed, 1 failed (`xseg_3.onnx` is refused by admission; known), 5 skipped, 173 GPU tests not run |
| P1 rights and P7 security, provenance and release tests (the new CI step) | 186 passed, 1 skipped, 1 deselected |
| V2 `lint`, `typecheck`, `types:check`, `atier:check`, `build`, `verify:offline`, `test:render-checks` | all seven exit 0 |
| V2 `test:e2e` (mock engine, not live) | 172 passed, 0 failed, all files in one run as CI does |
| V2 `verify:atier` | 60 round-trips passed against this PC's real engine (port 4440); settings unchanged afterwards |
| V2 `test:e2e:live` | **UNVERIFIED**, not run: it needs the owner to accept the consent step |
| `gen_update_manifest.py --check` | HEAD matches its dependency contract |
| `gen_update_manifest.py --check-working-tree` | Reports stale on this checkout: it hashes files that git converted to Windows line endings. The updater itself was fixed in P7C |
| Signed release record, temporary test key | `release_manifest.py verify` returned `SAFE` on this repository |

The tool versions, machine and provider facts are in [P7D-support-matrix.md](2027-v5/P7D-support-matrix.md).

## 2. Mandatory gate coverage

`coverage = executed at the required level / required`. A gate that was not run at its level counts as not covered.

| Required gate | Level | Covered |
|---|---|---|
| Full non-GPU Python suite | unit / integration | yes |
| Integration list | integration, both UIs built | yes |
| V2 static, build and offline gates | build | yes |
| V2 mock browser tests | browser, mock engine | yes |
| Generated contract check against a live backend (`verify:atier`) | live backend | yes |
| Live browser tests (`test:e2e:live`) | live engine | no |
| GPU render qualification, RTX 4070 | 600-frame A/B with controls | no |
| GPU render qualification, RTX 3060 Laptop | same, on that machine | no |
| Clean-machine install and offline install | clean host | no |
| Update and rollback on a real install | clean host | no |

**Coverage: 5 of 10.** Release would need 10 of 10.

## 3. CI

GitHub Actions failed on almost every V5 branch push from P5A to P7A. Earlier stage reports listed local results only.

| Cause | Where | Now |
|---|---|---|
| One browser test clicked Start while an earlier test's job was still queued in the shared mock engine | `workflow.spec.js:70`, P5E to P7A; reproduced locally in one ordered run | every browser test now starts with an empty queue |
| One browser test failed intermittently (`readiness.spec.js:49`, P6D) | not reproduced here | it now waits for the playhead before pressing M; **cause not confirmed** |
| `update_manifest.json` stale | P5A | fixed by later commits |
| One timing test failed once (`test_queue.py`, Windows, P6C) | did not recur | unchanged |

Added by P7D: the V2 checks also run on Windows (mock browser tests stay on Linux); the full CPU job builds both UIs and runs the serving and UI-contract tests, which skipped in every job before; it also runs the P1 rights and P7 tests outside the light profile, which skips about 1,360 tests. **The new CI jobs have not run on GitHub at the time of writing.** CPU CI is not GPU evidence.

## 4. Candidate against the baseline

- Python: 9,734 passed, 36 failed, 4 errors on 2026-12-21; see section 1 for now. The test sets differ, so this is not a like-for-like comparison.
- Quality lock (`QUALITY_LOCK.json`, P4C): **does not match.** `temporal_smoother.py`, `core.py`, `procmgr_batch.py`, `vfr_timing.py`, `segment_writer.py`, `finalize_output.py`, `util_ffmpeg.py` and `provenance_v2.py` changed in P6 and P7. The lock was deliberately left as it was. Before release, these need the P2 to P4 quality gate again, on real footage.
- Stage ledger: `validate_v5_stage_ledger.py` **fails** on this branch (451 errors, including 100 logs that were never committed and 24 hash mismatches). The `P*.json` receipts describe the 2026-12-21 tree.

## 5. Models and availability

Strict-free: **blocked**. No swapper plus recognition pair has admitted rights, so a public, rights-clean build cannot swap. On this PC, 20 exact files are approved by the owner. Those approvals are not redistribution rights. Details in the support matrix, `app/artifact_registry.json` and [V5_ARTIFACT_RIGHTS_REGISTER.md](V5_ARTIFACT_RIGHTS_REGISTER.md). No model was downloaded or admitted in this stage.

## 6. Installation and recovery

Install: in Pinokio, Discover, Download from URL, `https://github.com/rishabh4496/roop-ultimate.git`, then Download, Install, Start (see `README.md`). That installs `main`, which does not contain V5 yet.

| Recovery case | Evidence | Status |
|---|---|---|
| Fresh install | none | **UNVERIFIED** |
| Offline install | offline runtime tests only | **UNVERIFIED** |
| Restart | the engine on this PC was stopped and started; it reported this branch and passed the settings round-trip | seen working here |
| Resume and finished-part recovery | P6B unit and crash-write tests | tests only; no live resume |
| Repair | `install_state` and provisioning tests | tests only |
| Update and rollback | P7C unit tests; signed record verifies | tests only; Update refuses until a key and trust store exist ([RELEASE_SIGNING.md](../RELEASE_SIGNING.md)) |
| Native app (Pinokio launch) | none for this code | **UNVERIFIED** |
| Headless (`run.py --project`) | P6A tests | tests only; a real headless render needs the owner's consent flag |

## 7. Security threat table

| Threat | State | Residual |
|---|---|---|
| A website reads the local app (DNS rebinding) | fixed in P7A, both servers | the installed `main` build still has it |
| Another local account or program uses the app | accepted: the owner wants no token | anyone on this PC can use it |
| Share mode exposes the app to a network | off by default; HTTPS, origin, host and path checks; no token by owner decision | anyone who reaches the address can use it |
| A render without permission | terms plus per-project consent; withdrawable | consent cannot be proven by software |
| Crafted project, face set or model file | no pickle on load; size limits; exact-hash model admission | decoders are not sandboxed |
| A forged or altered output receipt | Ed25519 over the final bytes; key rotation and revocation | proves this install signed it, not who made it or that it is true |
| A malicious or altered update | signed candidate required; refuses otherwise | no publisher key provisioned yet |
| Data leaves the PC | none during a render; offline mode skips the update check | OS-level egress blocking not tested |

Details: [P7A.md](2027-v5/P7A.md), [P7B.md](2027-v5/P7B.md), [P7C.md](2027-v5/P7C.md).

## 8. Notices and dependency inventory

Code licence AGPL-3.0 (`LICENSE`, `NOTICE.md`). `tools/gen_sbom.py` writes the software and model bills of materials; the last release record held 448 components. It covers declared inputs, not installed native libraries. No vulnerability scan was run.

## 9. Rollback

This stage changed CI, two test files and these documents. Revert the branch to `v5-p7c-update` (`129cc64`). For the app itself, the updater's snapshot rollback is described in [P7C.md](2027-v5/P7C.md).

## 10. Before release (not done)

Real-footage quality gate for the changed files; 600-frame A/B on both GPUs; live browser run; clean-machine install, update and rollback; a publisher key; a rights-clean model set or an explicit decision to ship without one.
