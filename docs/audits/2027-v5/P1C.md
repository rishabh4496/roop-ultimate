# P1C — Reproducible GitHub-first installer, profile lock, offline bundle and lawful no-fee defaults

**Disposition:** `PASS_WITH_LIMITS` (20261220T180921Z). Acceptance is decided by the whole-prefix validator, not by this file.

Portable installer with a runtime profile record, an offline bundle (140 wheels, uv, FFmpeg, built V2 UI) with per-file SHA-256, offline-by-default launchers and a bundle SBOM. The first review failed; the re-review after fixes passed with limits. Carried limits have not been accepted by the project owner.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P1C-PROFILE-LOCK-SBOM | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C-PROFILE-LOCK-SBOM.json |
| P1C-CLEAN-INSTALL | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C-CLEAN-INSTALL.json |
| P1C-V2-BUILD-AND-LAUNCH | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C-V2-BUILD-AND-LAUNCH.json |
| P1C-OFFLINE-BUNDLE-EGRESS | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C-OFFLINE-BUNDLE-EGRESS.json |
| P1C-PLATFORM-QUALIFICATION | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C-PLATFORM-QUALIFICATION.json |
| P1C.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1C.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest app/tests/test_install_state.py app/tests/test_golden_clean_install.py app/tests/test_fresh_install_tensorrt.py app/tests/test_standalone_install.py app/tests/test_model_integrity.py app/tests/test_offline_operation.py -q` (cwd repo root): exit 0, 80 passed, 3 skipped — `docs/audits/2027-v5/evidence/logs/P1C-install-tests-20261220T180921Z.log`
- `python -m pip check` (cwd repo root): exit 0, 1 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1C-pip-check-20261220T180921Z.log`
- `npm ci && npm run lint && npm run build && npm run verify:offline` (cwd react-ui-v2): exit 0, 1 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1C-v2-ci-20261220T180921Z.log`
- `portable/run.bat --setup-only --offline` (cwd repo root): exit 0, 1 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1C-portable-windows-20261220T180921Z.log`

## Limits

- P1C was not run on a clean machine and outbound network traffic was not blocked or counted.
- No hash-locked dependency closure; the SBOM covers bundled wheels and archives only.
- Limit: the floating-download and unverified-download gaps are closed. A ROOP_FFMPEG_URL override now requires ROOP_FFMPEG_SHA256 (refused online and offline), a 'latest' URL with a digest is refused, and every built-in pin has a digest that _verify_sha256 checks. Carried: the two macOS evermeet.cx pins (bootstrap.py:74-77) have no published checksum and remain trust-on-first-download; the pins are recorded in the code comment at :60-66. Needs a re-pin from a source that publishes a digest, or an owner acceptance.
- Limit: normal Start still has two network-capable or unguarded steps. The npm ci repair (start_react.js:43-46 and :83-86) now breaks on the [build-verify] FAIL marker (:47-50 and :89-92), which resolves the skipped-break part. Still open: the npm ci repair runs whenever vite is missing and is not offline-guarded, and the unconditional uv pip install numpy==1.26.4 (:111-117) has no break. The numpy step is a no-op when the pin is satisfied, so it is a limit, not a blocker. Target: make Start offline-only and gate repairs behind the offline flag.
- Limit (not fixed): the bundle build still mixes indexes. bootstrap.py:605-607 passes --index-url <group index> together with --extra-index-url https://pypi.org/simple for each provisioning group, and the constraints file (:619-622) covers only exact == pins. A same-named PyPI package can still compete with the intended wheel for the non-pinned requirements. The constrained-lock fix is still needed before the bundle is treated as a reproducible closure.
- Limit (not fixed): no hash-locked closure and no SBOM. app/requirements.txt still has no --hash entries and install_dependencies still runs an unlocked uv pip install -r (bootstrap.py:306). The per-profile lock digest, wheel-hash inventory and native-binary SBOM the playbook asks for are not generated. The bundle inventory (files_sha256 in bundle.json) hashes the wheels that were built, which is an integrity record for the bundle, not a lock.
- Partly resolved, limit remains: _manifest_valid now requires installer_version == INSTALLER_VERSION (install_state.py:157-158), so a manifest from an older installer is rejected and the message at :199 is accurate. Carried: repository_commit in the manifest is not compared with the current HEAD, so a manifest from a different commit of the same installer passes. Target: compare repository_commit on check_ready and update.
