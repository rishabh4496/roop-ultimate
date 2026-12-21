# Live V5 resume state — 2026-12-21T07:17:00Z

## Current live override — 2026-12-21T07:17:00Z

This override supersedes all older resume claims below. The authoritative root lenient playbook SHA-256 is `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; the pinned stage manifest SHA-256 is `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.

Receipt records exist for P0A–P6D, P7A and P7B (33/42); stored next stage is P7C and P7B is `PASS_WITH_LIMITS`. The latest validator after manifest regeneration returned `valid=false` with 3 errors: unowned `docs/development/CONTRIBUTING.md`, unowned `update_manifest.json`, and computed `next_stage=P0A` versus stored `P7C`. P7C has no receipt.

The latest exact P7C combined test command reported 53 passed, 6 failed and 1 skipped with app Python 3.10.20/pytest 8.3.4. The six failures are `SyncBranchTests` setup failures cloning local Windows temporary origins as SSH remotes, before updater assertions; a test-fixture fix is active. Independent review rejected P7C pending fixes for unsigned `SAFE` admission, absent held job-admission fence, dependency/source rollback mismatch, unconfined staging root, and the ungated `sync` command. One source writer is active under the four-child cap.

Earlier SBOM tests passed 9 cases for declared inventories only. Manifest checks predate safety fixes and must rerun. P7D CI/docs static review found no blocker, but its required Python, integration and React gates and its support matrix, readiness receipt and independent review are not done. The historical 9,559 passed / 52 failed / 4 errors full-suite result is stale. No commits or pushes. Continue P7C remediation and verification before P7D; keep all older text below as historical only.

The current lenient root playbook supersedes older status text below. Ledger validation is `valid=true`, 31/42 accepted, no errors, `next_stage=P7A`, 121 warnings. The root playbook and handoff copy SHA-256 is `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`.

P7A is still active and has no receipt. A high-severity consent-revocation/render-start race was found after the last provisional test pass. Its fix and deterministic regression are in progress; no stage bind is permitted until they pass, final required/expanded security tests rerun, and an independent review is current. After P7A, continue P7B → P7C → P7D → P8A → P8B → P8C → P8D → P8E → P8F → P8G. Do not resume from the historical P1A checkpoint below.

---

# V5 implementation resume checkpoint

## Latest P1A checkpoint — 2026-12-20 02:51 UTC

P0A–P0D remain accepted (`PASS_WITH_LIMITS`); `stage-ledger.json` still points to P1A. No P1A receipt, five required check records, or accepted independent review exists. The current rights overlay contains 112 records: 89 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, and 8 `CANDIDATE`; it has zero `STRICT_FREE` admissions and zero acquisition URLs. A blocked strict swap chain is an explicit product limitation; it does not by itself prevent an inventory-stage PASS, but the P1A dependency-closure gate is not yet proven.

The latest candidate records now map recognition aliases, MuseTalk components, CLIPSeg’s ViT-B/16 plus `rd64-uni-refined.pth`, KEEP, FastSAM, MobileSAM, face occluder, Wav2Lip, production RetinaFace 10G, the app SAM2 directory, YOLOFace/XSeg3 source declarations, and dynamic Tile Diffusion. An independent re-review verified those mappings but found remaining unresolved closures for MuseTalk’s repository/package assets, KEEP’s source and package environment, and arbitrary Tile Diffusion bundles. Do not treat record presence or source-declared metadata as verified rights, bytes, or a closed dependency graph.

Current evidence: the exact mandatory P1A model-test command exits 2 during collection because `onnx` and `insightface` are absent from the available Python 3.10 environment; this is unverified test evidence, not a demonstrated source regression. The mandatory loader census exits 0 but is static. The supplemental focused rights suite passes 29 tests, including paid/account gating, restricted grants, unsupported/not-supported platforms, alias denial, and non-mutation; pytest emits an ignored pyreadline teardown OSError after the passing summary. No package install, model download, app runtime, media render, or hardware check was performed.

No P1A receipt or check artifacts were created. Keep P1B unaccepted. Resolve the remaining closure records, run the exact mandatory command in an already available rights-compliant test environment, obtain a review against the frozen candidate, then create a receipt only if all manifest gates are evidenced. Mixed-stage `utilities.py` and `model_integrity.py` ownership remains unresolved.

## Work and process so far

P0A–P0D are accepted by the current whole-prefix validator. P0D’s five mandatory commands passed; API access and legacy import remain `UNVERIFIED` because `uvicorn`/`torch` are absent, and UI build remains `UNVERIFIED` because `tsc` and the React UI 2 dependency tree are absent. The fresh P0D review recommended `PASS_WITH_LIMITS`; the validator returned `valid: true`, no errors, `next_stage=P1A`. Earlier P1A work was static inventory/policy work; no model downloads, package installs, model-byte checks, real inference, or hardware/quality qualification occurred. The current P1A read-only preflight found a required-command coverage gap and unresolved mixed-stage file ownership, recorded below. No later-pillar stages have accepted receipts.

Current P1A changes in this worktree include:

- `app/artifact_registry.json`: schema-2 rights overlay now has 112 records and no `STRICT_FREE` admissions. All 43 FaceEngine `MODEL_ZOO` keys have `zoo:` aliases. The app Alpha and FaceEngine AlphaFace records are separate; app GPEN-BFR-512 and FaceEngine `gpen_bfr_512.onnx` are separate. VisoMaster source-declared sizes/hashes and selected RestoreFormer/HyperSwap source metadata are recorded as unverified, never byte-verified.
- `app/roop/artifact_registry.py`: requires a non-empty `publisher_revision`, rejects a `VERIFIED` size/hash status with no corresponding value, and refuses strict admission for explicitly unverified/mutable publisher revisions.
- `app/tests/test_artifact_registry.py`: covers those revision/status cases and FaceEngine alias coverage.
- `app/roop/processors/FaceSwapInsightFace.py`: `_initialize_dfm()` checks exact path admission before loading.
- `app/tests/test_stage3_dfm_adapter.py`: added a direct-initializer denial case; pytest could not run in the app environment.
- `docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md` and `docs/development/FREE_INSTALL_PROFILE.md`: updated to state P1A is incomplete/FAIL and to link this handoff.

Earlier unreceipted P1B candidate changes are also present in this worktree and must not be described as a completed stage: `app/roop/model_integrity.py`, `app/roop/utilities.py`, `app/roop/core.py`, `app/tests/test_model_caller_urls.py`, `face_engine/utils/downloads.py`, `face_engine/core/registry.py`, and `face_engine/tests/test_runtime.py`. See the prior task transcript/history for their exact scope. Do not commit or push these until the owner asks after the full project.

## Verification actually run

These focused checks passed after the latest code/data edits in this checkpoint:

| Check | Observed result |
|---|---|
| `cd .worktrees/feat-roop-ultimate-2027 && py -3.10 -m pytest app/tests/test_artifact_registry.py -q` | 19 passed. |
| `cd .worktrees/feat-roop-ultimate-2027/app && export NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && G:/pinokio/api/roop-ultimate/app/env/Scripts/python.exe -m unittest tests.test_core_startup_offline tests.test_model_integrity -v` | 31 passed. |
| `cd .worktrees/feat-roop-ultimate-2027 && py -3.10 -m pytest app/tests/test_model_caller_urls.py -q` | 1 passed. |
| Inline synthetic call to `FaceSwapInsightFace._initialize_dfm()` with an unqualified temporary path | Denied before model/session load; assertion passed. |

An attempted pytest invocation for the DFM test file did not run: the app interpreter reports `No module named pytest`. The inline DFM check is not a substitute for the repository test. The global Python environment previously failed full `face_engine` test collection because `onnx` is missing. The 19/31/1 checks above do not pass the P1A stage gate.

## Not done / not verified

- No P1A JSON/Markdown receipt; the stage ledger points to P1A, the first unaccepted stage.
- No full repository test suite, clean installation, full loader-to-artifact crosswalk, complete model/package dependency DAG, or all hidden-download paths verified.
- No exact model bytes/signatures, license grants, training-data rights, anonymous acquisition, package SBOM, or per-platform native closure verified.
- No authorized held-out media, real inference, UI/browser acceptance, output quality, GPU parity, hardware soak, or release certification performed.
- No commit or push.

## Independent P1A findings to resolve

1. **P1A independent review: `FAIL`.** `app/roop/recognition_registry.py` downloads through `requests.get` without the rights overlay; a blocked Buffalo recognizer can still be fetched. `app/roop/processors/Lipsync_MuseTalk.py` falls back to online model resolution. Individual MuseTalk UNet, VAE, and Whisper assets lack records. Add the missing inventory/crosswalk and handle enforcement at the proper sequential stage.
2. **Other hidden/load routes remain uncrosswalked.** Static audits identified KEEP sidecar checkpoint/dependency acquisition, CLIP side-loaded checkpoint loading, frame/converter/CSCS routes, mask/enhancer/lipsync/geometry assets, startup prewarm and runtime package branches. The census names some paths but does not map every concrete artifact and dependency to records.
3. **DFM:** normal upload/discovery/selection paths are fail-closed; a direct initializer path guard was added and the inline smoke passed. The pytest-based regression test remains unrun, and per-file DFM/sidecar evidence is not recorded.
4. **Schema/test gaps:** paid/account-gated and unsupported-platform denial cases are still missing. Review also identified missing validation/tests for path normalization/traversal, acquisition URL syntax, and malformed optional/nested metadata. Publisher revision and verified size/hash contradictions were fixed and covered by the 19-test run; other schema items remain open.
5. **SAM2:** the audit found app paths recorded without the loader's `app/models/sam2/` directory and runtime dependencies not represented. This was not corrected before stopping. The separate FaceEngine cache record is under a different model root.
6. **Rights facts:** the strict swap + compatible recognizer chain remains blocked. The 43/43 zoo aliases prove name coverage only. Source-declared hashes/sizes are not byte verification or permission. ReSwapper 256 wording and several source/license locators still need correction/review.
7. **Runtime docs:** the runtime audit found UI lock/fallback wording that conflates root, `react-ui`, and `react-ui-v2` install paths; portable `uv` is version-pinned but not hash-verified; platform-specific FFmpeg sources and selected PATH binaries need clearer status. These docs were not corrected before stopping.

Do not loosen the rights/identity facts to manufacture a pass. P1A may ultimately pass as an inventory-and-policy stage with explicit limits while the strict swap chain remains blocked, but the independent review says the current inventory is not complete enough for that receipt.

## V5 document and evidence map

Authoritative source: the external playbook listed above. Repository-owned records and handoff documents:

- `docs/audits/UPGRADE_CONTRACT.md`
- `docs/audits/2027-v5/stage-ledger.json`
- P0 records: `P0A`–`P0D` are accepted; `P0D.md` and `P0D.json` contain the evidence and conditional limits.
- Stage evidence/schema: `docs/audits/2027-v5/evidence/v5-stage-manifest.json`, `docs/audits/2027-v5/evidence/v5-stage-ledger.schema.json`
- P0 evidence artifacts and logs: `docs/audits/2027-v5/evidence/` (includes the tracked-path inventory, environment probe, test/check logs, and ledger validation logs)
- P1A source evidence: `docs/audits/2027-v5/evidence/P1A-rights-primary-sources.md`, `docs/audits/2027-v5/evidence/P1A-runtime-license-sources.md`
- P1A inventory/policy: `docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md`, `docs/development/FREE_INSTALL_PROFILE.md`
- Environment/update contracts: `docs/development/ENVIRONMENT_CONTRACT.md`, `docs/development/UPDATE_CONTRACT.md`
- This handoff: `docs/audits/2027-v5/RESUME.md`

There is intentionally no `P1A.md` or `P1A.json` receipt yet. The ledger and full evidence directory are the navigation point for the next session.


## Latest P1A preflight — 2026-12-20 02:16 UTC

The manifest requires five P1A checks and two mandatory commands. No current P1A receipt, canonical check records, command logs, or independent review exist. The strict artifact inventory records 92 entries as blocked/candidates with no `STRICT_FREE` admission; this can describe a blocked strict swap chain but does not prove the loader crosswalk is complete. The exact P1A required test command does not include `app/tests/test_artifact_registry.py`, where dependency-cycle, alias, rights, and strict-admission negative tests live. Move those assertions into a listed test target or otherwise make the exact allowed command collect them before using them as gate evidence. `app/roop/utilities.py` mixes P1B downloader/TLS and P1D archive extraction, and `app/roop/model_integrity.py` mixes P1A admission with P1B repair; do not assign either whole file to a single stage without splitting or a manifest-approved ownership boundary.
