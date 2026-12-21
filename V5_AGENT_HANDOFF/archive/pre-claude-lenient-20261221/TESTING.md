# P2C test evidence at pause — 2026-12-20T22:10:41Z

The exact and expanded P2C suites passed before later association edits. Do not treat them as current-source verification. The selected-route patch has a newer focused result: `app/tests/test_selected_face_regression.py -q -p no:cacheprovider` through `V5_AGENT_HANDOFF/tools/run_pytest.py` → **24 passed**, exit 0. Pytest printed an ignored pyreadline destructor error after the summary; the process exit code remained zero. At pause, no shared suite was running by agent report, but Claude should verify live processes. Rerun the exact manifest suite once after relevant edits settle.

```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py app/tests/test_selected_face_regression.py -q -p no:cacheprovider
```

| Scope | Log | Result |
|---|---|---|
| Exact mandatory 11-file P2C identity suite | `docs/audits/2027-v5/evidence/logs/P2C-identity-tests-20261220T212729Z.log` | exit 0; 199 passed, 5 skipped, 1 warning, 14 subtests; baseline before latest fixes |
| Expanded focused P2C suite | `docs/audits/2027-v5/evidence/logs/P2C-coordinated-focused-20261220T212501Z.log` | exit 0; 489 passed, 5 skipped, 3 warnings, 17 subtests; baseline before latest fixes |
| Selected-face regression file, after single-person near-tie fix | command above; latest direct result not yet saved as a worktree evidence log | exit 0; 24 passed |

The independent review reports that the exact invocations are not embedded in the two saved logs. Use the canonical runner from the worktree and the command stored in the manifest when rerunning.

---

# Historical testing records — 2026-12-20 19:05 UTC (pause handoff)

Run from the worktree root (`G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`), never put Python310 on `PYTHONPATH`:

```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py <paths> -q -p no:cacheprovider
```

## Latest verified stage & targeted logs (in worktree `docs/audits/2027-v5/evidence/logs/`)

| Log | Exit | Result | SHA-256 |
|---|---:|---|---|
| `P2A-detection-tests-20261220T185301Z.log` | `0` | `86 passed, 1 warning, 11 subtests passed` | `40b1cde7f61043eaf36358e2d6b750b51472ba9ad5ca1bec08321d9648879566` |
| `P2A-supplemental-20261220T184854Z.log` | `0` | `89 passed, 1390 subtests passed` | `6ee1631cdddad52a9de7b7a876d626a71be7f5ce1a1a7668b425d8f089fc5baa` |
| `P2B-alignment-tests-20261220T185230Z.log` | `0` | `162 passed, 1 warning, 265 subtests passed` | `832ec5c11865d26a17018db8256babeac87e8c14b765bc25e75e06e893b95333` |
| `P2B-supplemental-20261220T185301Z.log` | `0` | `47 passed, 1 warning, 5 subtests passed` (includes `tests/test_angles.py`) | `9d3e8054fa67888c0c3ec8bc87ce2f932a2ff7992bc8509461e71d8d22498bdf` |
| `P2C-identity-tests-20261220T185911Z.log` | `1` | `2 failed, 183 passed, 5 skipped, 1 warning, 6 subtests passed` (regressions in `test_swap_identity_isolation.py`) | `a5970e41fe1c3cba739f95b3a2388806fba4969488958a73d9cf552a898158a6` |
| `P2D-ownership-tests-20261220T185911Z.log` | `0` | `145 passed, 8 skipped, 1 warning` | `652d75dfc37c0a1ec2d1f4b3b327e0a61881bdab0bccaa1d8559a3ae4684e77d` |
| `P3B-compositor-tests-20261220T185911Z.log` | `1` | `1 failed, 187 passed, 1 warning` (regression in `test_mouth_custody.py`) | `f30976590a30b4fd2561ca065d98cc4a8504c4891affac38775a1f1eab1fc1fd` |

Other verified checks from this session:
- `tests/test_stage9_temporal_tracking.py app/tests/test_auto_angles_intake.py`: exit `0`, `38 passed in 0.59s`.
- `scripts/verification/check_api_mock_parity.py`: exit `0` (`backend routes 214 | mock routes 164`).
- `react-ui-v2`: `lint` (`0`), `types:check` (`0`), `test:render-checks` (`0`), `build` (`0`, 454 ms), `verify:offline` (`0`, 198 files). `typecheck`, `atier:check`, `verify:atier` fail because `typescript` is not installed in `node_modules`.
- Unpiped validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` → exit `0`, `valid=true`, `errors=0`, `warnings=137`, `next_stage=P2C`.

## Full suite status

- Antigravity's fresh background full-suite run (`task-1233`, started `18:49:29Z`) was **cancelled cleanly on pause**; no complete post-`P2C/P2D/P3B` full-suite log exists yet.
- Latest completed full-suite log (`logs/full-suite-20261220-handoff.log`, summarized in `logs/full-suite-20261220-handoff-summary.txt`, mixed snapshot while edits occurred):
  `74 failed, 9275 passed, 155 skipped, 4 deselected, 9 xfailed, 8 warnings, 44 errors, 2792 subtests passed in 1117.31s (0:18:37)`, `EXIT=1`.
- Previous full run (`logs/full-suite-20261220-after-fixes.log`): `104 failed, 8892 passed, 172 skipped, 58 errors` in `14 min 16 s`.
