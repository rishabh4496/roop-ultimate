# P7C — Transactional update, rollback, SBOM and release manifest

**Evidence-backed status: `PASS_WITH_LIMITS`**

## Follow-up, 2026-12-23 (branch `v5-p7c-update`)

**Status: `PASS_WITH_LIMITS`.** The stage below was already built. This pass compared it with the packet again. No second agent reviewed it.

### Fixed

| Finding | Severity | Fix |
|---|---|---|
| With no new code, Update reinstalled packages while jobs were queued or paused, or with local edits | high | refused, nothing changed |
| An update cut off during activation was reported recovered although tracked files were half-changed | high | stays fenced until the owner restores the files; nothing is reset for them |
| Nothing could produce the signature the updater requires | gap | `sign-update` (`docs/RELEASE_SIGNING.md`) |
| No release record: file inventory, contracts, tools, SBOM, device receipts | gap | `tools/release_manifest.py` build / sign / verify |
| SBOM had declared inputs only | gap | fonts, source commit and, for a release, installed Python packages, ffmpeg and node |
| Opening the System screen contacted GitHub; offline showed nothing recorded | gap | only "Check now" contacts it; the last check and its time are shown |
| Stale V2 generated types were not checked before activation | gap | health check `generated-types` |
| Launchers and the model manifest could change without review | gap | added to the gated files |
| Rollback did not check the rights registry it started from | low | recorded in the snapshot and compared |
| On a Windows checkout with line-ending conversion, 20 of 21 gated files looked changed, so no update could be judged safe | high | installed content is read from the commit, not the converted files |

The statement below that the SBOM covers declared inputs only is superseded for release builds.

### Checks

- Backend suite (non-GPU): 10,344 passed in 28 parallel parts; 8 failures there, all in two files that collide on the render lock or the Windows temporary folder. Those files pass when run alone (88 passed with the new tests).
- `test_p7c_update.py`: 22 tests, each seen failing before its fix.
- `gen_update_manifest.py --check` / `--check-working-tree`: run after the commit.

### Still open

- **No publisher key or trust store exists on any machine, so Update refuses.** Unchanged from the 12-21 review (P7C-R8); the command to make one now exists.
- The V2 and V1 builds still run after activation, not in staging; package changes are not rolled back (`RECOVERY_REQUIRED` until repaired).
- A power cut during staging can leave a temporary checkout under `.update-staging/`.
- `verify` does not check installed packages or model files; model digests are recorded only with `--hash-models`.
- `UNVERIFIED`: vulnerability scan, license audit, clean-host install and live update, real power cut, device receipts for both GPU profiles.

## Implementation

- The Pinokio update launcher applies the verified candidate before marking the install incomplete. A refused update preserves the previous ready state.
- An already-current source SHA uses a snapshot-backed post-update transaction so dependency/UI refresh can finish without pretending a source update occurred. Interrupted package mutation remains `RECOVERY_REQUIRED` until repair is proven.
- Update admission checks detached Ed25519 signatures over the candidate SHA and canonical manifest digest, the exact HTTPS origin allowlist, key identity/revocation, dirty state and active work. Project resume, headless render, queue, autotune, API benchmark and normal CLI benchmark entry paths hold the runtime admission lease across their relevant work.
- The generated manifest covers the V2 package/lock inputs and the rights registry. The SBOM generator records declared Python/npm inputs and registry-declared model-rights entries only.

## Verification

| Check | Result | Evidence |
|---|---:|---|
| Manifest-pinned update suite | **75 passed, 1 skipped, 0 failed** | `evidence/P7C-required-update-tests-final-20261221-resume.log` — SHA-256 `04bcb7f021a24b8ac4ba85b5f7c3ea95b1af96e15ce15aeb0f80045238aace6d` |
| Supplemental update-lock/project/queue suite | **72 passed, 0 failed** | `evidence/P7C-admission-lock-project-queue-final-20261221-resume.log` — SHA-256 `fd0932847f5bd520361556665633512a19abfad6619e936c532ec0b0eae094e3` |
| SBOM unit tests | **9 passed, 0 failed** | `evidence/P7C-sbom-tests.log` — SHA-256 `cd4f526f50523b4697ab0ccdb29938deaf4039abe5be0f9f14fad66aa9262e4f` |
| Generated manifest at HEAD and working tree | **Both passed** | `evidence/P7C-manifest-checks-final-20261221-resume.log` — SHA-256 `b4d200f7d4bf78bd2d784dc899ffd9165fb6b7db21529d81a222f1cde671dc34` |
| Pinokio JavaScript syntax and repository diff check | **Both passed** | `evidence/P7C-launcher-diff-check-final-20261221-resume.log` — SHA-256 `0e0d7b8a8d2c8387924e060d4d3f9e4aeadedec29e07e893428a146ecb1b3e30` |
| Independent review | **PASS_WITH_LIMITS** | `evidence/reviews/P7C-independent-review-20261221.md` and `.json` |

## Limits carried forward

- No production publisher trust store/key or clean-host live update was available. Publisher verification fails closed; real updates remain unavailable until release trust is provisioned. The current lenient receipt records clean-host verification as `UNVERIFIED` under `PASS_WITH_LIMITS`.
- The pinned manifest still has an old `allow_unverified: false` field for clean-host rollback. The actual lenient binder/validator path was independently checked and accepts the root playbook’s `UNVERIFIED` handling; the manifest was preserved to avoid invalidating prior receipt hashes.
- The deprecated Gradio callback has a generator-lifetime lease but lacks a callback-specific integration test. A duplicate `core.run()` benchmark path is unguarded but was not reachable through the normal guarded CLI route in the independent call-site review.
- The SBOM is limited to declared Python/npm inputs and registry-declared model-rights entries; installed/native closure, verified model bytes, vulnerability scanning and a full license audit are not covered.

No commit or push was made.
