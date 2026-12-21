# P1C independent review: installer, profile lock, offline bundle

- Reviewer: P1CReviewer_20261220
- Writer: claude-p1c-writer
- Decision: **FAIL**

## Tests and logs

- Re-run from the app venv via `run_pytest.py`: `test_install_state`, `test_golden_clean_install`, `test_fresh_install_tensorrt`, `test_standalone_install`, `test_p1c_offline_bootstrap` -> **35 passed, 2 skipped, exit 0**.
- Logs: `P1C-v2-ci` exit 0, `P1C-pip-check` exit 0, `P1C-install-tests` exit 0.
- `P1C-portable-windows` exit 1 (no wheel bundle). Left as is; no bundle was built and `run.bat` was not run.
- `P1C-bundle-build-20261220.log` is incomplete (it stops during a 3.3 GB torch download). It is not evidence.

## SHA-256 of reviewed files

- `install.js` 420b7e819aa59b17914843ca264443e1e085256debf2672e625601d4922480ad
- `update.js` 4b140ba15de27448f94501d13b3eb24c056434d9038b8568b319a814e25b24b2
- `react-ui/scripts/verify-build.mjs` 4e8aafb2f0e9b6340a0903d804f9dadce709099f857bd39578e449c4fd318bba
- `app/install_state.py` 8f00d37003104f4d78b738925ac60fb476f4991530b120aa59391463017df185
- `app/roop/backend_manager.py` c7ceeb57d37c422c55ea90b772bf283e833f0a1cef8f9f8af4988d72d46a4052
- `portable/bootstrap.py` 7a116f7aafa102278a625dcceb5466a4c0b2256d8c66d5e8ab5f7ab0d2f46f26
- `portable/run.bat` 368962e0c4200dccc502a8f72e0ac564c156d4a8d22f3135d1106e2550de555f
- `portable/run.sh` ef355b368679a3350d297bf3afe7a891127d44ac669c3d1bedbe537438a11bd0
- `start_react.js` 7d50e834d1e743b3f9855fa20f4b212d2514e6668483a2ccc1bb51afdb1008ee
- `app/verify_ort.py` d31603feb2eea5eb70ac4b2ea75ef08f232ad7408243f378a75b76b16ce14dca
- Tests: `test_install_state.py` 8cf9c7d6…, `test_p1c_offline_bootstrap.py` 4944275f…, `test_standalone_install.py` d0b20021…, `test_golden_clean_install.py` 8d5174b4…, `test_fresh_install_tensorrt.py` b78a4535…

## Findings

### Blocked (must fix before P1C passes)

1. **FFmpeg early return skips ffprobe and the smoke test.** `portable/bootstrap.py:446-455` returns as soon as `ffmpeg` exists. `ffprobe` is never checked, and no `-version`, codec or encode/decode smoke runs. The only probe, `ffmpeg -encoders` (`:476-486`), runs only after a fresh extraction.
2. **Floating and unverified FFmpeg downloads.** The "latest" refusal fires only when a digest is also set (`bootstrap.py:461-463`; again `:560-562`). A `ROOP_FFMPEG_URL` pointing at `/download/latest/` with no digest downloads unverified, because `_verify_sha256` returns on an empty digest (`:169-172`). The macOS `evermeet.cx` pins are trust-on-first-download, measured by the installer rather than published (`:74-79`), which the playbook does not allow for a trusted pin.
3. **Launchers ignore the bundle's offline default.** `bootstrap.py` treats a present `portable/wheels/bundle.json` as offline (`:692`), but `run.bat:36-37` and `run.sh:59-61` honour only an explicit `--offline`. With a bundle that lacks the uv archive, the launchers fetch uv from GitHub (`run.bat:51`, `run.sh:76`), and `uv venv` can reach the network (`run.bat:64-67`, `run.sh:85-88`). An offline missing artifact should fail clearly, not pull.
4. **The V2 UI build is outside the offline inventory.** `_bundle_files_sha256` digests only `wheels/` and `vendor/` (`bootstrap.py:181-193`). Offline `ensure_ui` accepts any `dist/index.html` (`:489-492`), so a truncated or stale build passes. The completion check in `install_state.py` tests only that the file is non-empty (`:275-300`).
5. **Normal Start can reach the network and skips the install-failure break.** `start_react.js:43-53` (react-ui-v2) and `:80-90` (legacy react-ui) run `npm ci` when vite is missing, with no `ci-failed` marker and no break. `start_react.js:104-113` runs `uv pip install numpy==1.26.4` on every Start. The playbook requires offline-by-default startup, and `install.js` already uses the marker, so the two paths disagree.
6. **The completion manifest records local absolute paths.** `app/verify_ort.py:341` writes `sys.executable`, and `:350` writes the onnxruntime module path. `install_state.py:294-312` merges them into `.pinokio-install-complete.json`. These reveal the install location, and on a profile under `C:\Users\<name>` the account name. Store repo-relative paths or digests.
7. **The bundle build mixes indexes without a constrained lock.** `bootstrap.py:581-592` adds `--extra-index-url https://pypi.org/simple` next to each group's `--index-url`. A same-named PyPI package can then compete with the intended one. The constraints file (`:598-603`) covers only pinned packages. The playbook prohibits this without a constrained lock.
8. **No hash-locked closure and no SBOM.** `app/requirements.txt` has no `--hash` entries (0 found). `bootstrap.py:300` installs it unlocked, and no per-profile lock digest, wheel inventory or native-binary SBOM is produced. The playbook requires all three for P1C.
9. **The completion manifest is validated by key presence only.** `_manifest_valid` (`install_state.py:146-158`) checks the schema, a set of keys and `verification_passed`. It does not compare `installer_version` or `repository_commit` with the current installer or HEAD. The "from an older installer" message at `:199` is therefore never enforced. After a `git pull` that changes code without Update, Start still sees a valid READY marker. The portable path writes no completion manifest, and no launcher checks one (`bootstrap.py:692-700`).

### Resolved (verified)

10. The npm fallback to `--legacy-peer-deps` is removed. `install.js:59-64`, `:90-102`, `update.js:106-111`, `:129-136`. `verify-build.mjs:30-32` prints the break marker.
11. Offline dependency installs are offline: `--no-index` with the wheelhouse, `ROOP_OFFLINE=1` for `provision_runtime` (`provision_runtime.py:156-168`), bundle validation before use, and the stamp written only after success (`bootstrap.py:256-310`).
12. Archive extraction is bounded and safe. Member paths are checked, size is capped, files are copied to a temp name and replaced, and partial downloads are removed (`bootstrap.py:338-445`). The uv digests agree across `run.bat`, `run.sh` and `bootstrap.py`, and a test checks that.
13. The TensorRT change in `backend_manager.py` matches the documented policy: no TensorRT on the RTX 3060 6 GB tier (`AGENTS.md:84`, `CUDA_EXECUTION_POLICY.md:265`). It reverses HEAD, which returned True for every device, so it belongs in the release notes.

## Scope limits

I did not build a bundle, run `run.bat` or `run.sh`, or perform a clean install. I did not review `react-ui-v2` `verify:offline` beyond the P1C log, the TypeScript root prerequisite, the Pinokio UI, or per-platform install evidence. The completion manifest was checked by reading the writer, not by inspecting a generated manifest.
