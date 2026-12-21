# Evidence index

## Update 2026-12-20 17:42 UTC (Claude Code, lenient gate)

- Validator: exit 0, valid=true, next_stage=P1C, errors 0, warnings 75. Accepted prefix: P0A, P0B, P0C, P0D, P1A, P1B (6/42). Log logs/whole-prefix-validation-20261220T174213Z.log SHA-256 e0b2a7e872560c39084a7ec3a2694674cb2152b1df8fb836077919f637dae727.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, dirty entries 496. Validator SHA-256 c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121; ledger test SHA-256 faeb3801186d5d2627a9bc963d1bf0dcce77a507bd7d7f9ec14b532a3438506b; ledger SHA-256 f53529a884bf1df729d300e95c94013b44721823d5a5e5967431f55667bb1bf1.
- Owner decision still in force: "Keep it lenient". Sub-agent limit: two (Haiku).
- P1B requalified and accepted: an independent review first returned FAIL (quarantine race, cleanup flake); both fixed, re-review PASS_WITH_LIMITS. Tool: tools/rebind_p1b.py.
- After P1B: admission now precedes quarantine in repair_artifact (one carried item); pose_embedding_for_target added (stage0 table was unbuildable); head fade restored in expression_fidelity (was a NameError at the base commit); detector failures now reach the job log and result; queue snapshot tolerates an unset output path.
- Required tests pass for P1D (102), P1E (15), P1F (85), P2A (86), P2B (162); P1G (27). These stages still need receipts and reviews.
- P1C BLOCKED on the owner: its required commands run `npm ci` in react-ui-v2 (no node_modules here) and `portable/run.bat --setup-only --offline`, which install packages; `pip check` fails because the shared venv has omegaconf 2.4.0 and hydra-core needs <2.4. Installing or changing the venv was not authorized.
- Disclosure: running the base commit's tests from a scratchpad export downloaded about 360 MB of models into that scratchpad folder (scratchpad/baseline_head/app/models). Unused; not deleted.
- Not verified: real media, GPU render, RTX 3060, a real Pinokio install.

Everything below this line predates the update above.

## Update 2026-12-20 17:24 UTC (Claude Code, lenient gate)

- Validator: exit 0, valid=true, next_stage=P1B, errors 0, warnings 161. Accepted prefix: P0A, P0B, P0C, P0D, P1A (5/42). Log logs/whole-prefix-validation-20261220T172407Z.log SHA-256 7a0b867e01150bd556403644da418b5e7287f5c6d604340672562203dc74b48c.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, dirty entries 486. Validator SHA-256 c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121; ledger test SHA-256 faeb3801186d5d2627a9bc963d1bf0dcce77a507bd7d7f9ec14b532a3438506b; ledger SHA-256 8a8b064a165b5b1598ebaae58ae14e1a2a8b84925317bff39e3fd3834fe436a9.
- Owner decision: "Keep it lenient" (changed product source and unlisted files warn; `--strict` blocks; data, logs, reports and reviews stay hash-exact). Owner also limited sub-agents to two and asked to keep going.
- P0C requalified with an independent review (PASS_WITH_LIMITS): docs/audits/2027-v5/evidence/reviews/P0C-independent-review-lenient-gate-20261220.json. P0D and P1A receipts changed only in their dependency hashes.
- P1B was removed from the ledger prefix: its report asks for a new independent review. Required command passed 121, skipped 1, on reruns; one intermittent failure of test_corrupt_model_is_quarantined_when_replacement_fails was seen once and is being traced.
- App fixes: non-frontal router constructed and reset (off unless ROOP_NONFRONTAL_MASK=auto); far-cheek taper restored in mask_engine.anatomy (caller still passes yaw 0); preview HUD pose; 68-point autorotate condition. P1C: 6 GB TensorRT denial tests, strict npm ci with a ci-failed marker in install.js and update.js.
- Playbook copy restored at the repo root (the P0C reference command reads it there); original stays in V5_AGENT_HANDOFF.
- Receipts before requalification: V5_AGENT_HANDOFF/backups-pre-manifest-edit/pre-requalify. Tool: V5_AGENT_HANDOFF/tools/rebind_p0c_lenient.py.
- Not verified: real media, GPU render, RTX 3060, a real Pinokio install. Three old test files import modules absent from the base commit (angle_portfolio, stab_dedup, procmgr_stabilization).

Everything below this line predates the update above.

Updated UTC: 2026-12-20 17:02 UTC.

## Current worktree and contract

- Worktree: G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
- Branch / HEAD: feat/roop-ultimate-2027 / 0a1581153bab653d8c7257df8d6b3fd2736d8c83
- Current status entries: 454 from git status --short --untracked-files=all at 16:41 UTC.
- Playbook SHA-256: 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c
- Manifest SHA-256: ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39; 42 stages.
- Stored ledger SHA-256: 51e65abc31872d9320085683a1771d1b5c3bfcf1ca5ca0b67c343751a76cc05e; stored next_stage P1B.
- Current validator source SHA-256: 6e2dfad5e0b83666840ef087ad1218e04f10c4c44e5697b5285796518216560a.
- Current validator test SHA-256: 4cb47696067cfaa2b3c1181726285ef45cfe5eb95df00a8d1cc2372345e3454a.

## Latest full-prefix output (stale)

| Result | File | SHA-256 | Limitation |
|---|---|---|---|
| invalid; 24 issues; computed P0C; stored pointer P1B | docs/audits/2027-v5/evidence/P0C-prefix-validation-requalification-20261220T1612Z.log | 0c669ca8a2e9554710a51150800717fed1bc2086275f8219d58bf1341902fb09 | No process exit code or accepted_stages in captured JSON; predates current validator/test changes. |

## Current focused validation

| Result | File | SHA-256 | Limitation |
|---|---|---|---|
| P0C ledger tests: exit 0, 87 passed, 1 skipped | docs/audits/2027-v5/evidence/logs/P0C-stage-ledger-focused-20261220T163653Z.log | 65b2475a7642e1e27dc94fa5ea5c027d112f84eb9f50a32e68f32ad20ad3d5f4 | Focused tests only; not a fresh full-prefix validator or independent review. Pyreadline teardown OSError followed the passing summary. |
| Earlier P0C rerun: exit 1, 3 failed, 84 passed, 1 skipped | docs/audits/2027-v5/evidence/logs/P0C-stage-ledger-focused-20261220T163139Z.log | 07f592eb76d9c0664196c37964f944cdce0d1ce0b57d3104bb7e0ebae93425f1 | Superseded by the later 87-pass run; retained as failure history. |

## P1B required and supplemental evidence

| Result | File | SHA-256 | Limitation |
|---|---|---|---|
| Required safe suite exited 2 during collection; missing torch, onnx, insightface; no test bodies ran | docs/audits/2027-v5/evidence/logs/P1B_SAFE_ACQUISITION_PY310_20261220T163707Z.log | f062e8c575274b0a3152dcb37b7af36ac2d39c2f298495f96538e180f922c055 | Python 3.10 / pytest 9.1.1; also reports missing nvidia runtime. No packages installed. |
| Parent app/env attempt exited 1 because pytest was unavailable | docs/audits/2027-v5/evidence/logs/P1B_SAFE_ACQUISITION_PARENTENV_20261220T163510Z.log | 4ba550cdd02e2efad6589d284c07e6e1da413838fee253c1cfdba5db3afcc0ce | Did not collect tests. |
| FaceAnalysis admission negative tests: 4 passed, 1 warning | app/tests/test_p1b_faceanalysis_admitted_bundle.py; docs/audits/2027-v5/evidence/logs/P1B-faceanalysis-admission-negative-20261220T162702Z.log | Test SHA 96ef71bce118afecec0c64f67518dd0b196c79d04665ff17f3750b9f1bc49f84; log SHA 073df0357ed9ce036ff037973f315c1265f36cc9003ce71c13c11cc93ed8bab7 | Synthetic bytes and mocked admission/loader; not a real model smoke. Summary JSON SHA 5e6cd574fe5a87b1b7f16af395f2e0989eb51918de85cbc1245a75f9bac0e318. |
| Recognition engine admission tests: 2 passed | app/tests/test_p1b_recognition_engine_admission.py; docs/audits/2027-v5/evidence/logs/p1b-recognition-engine-admission-20261220T163124422Z-c193f307.log | Test SHA 2bd6e0ebad5f38eb29696c658713999f894e3f6cb70182a7e21c68bb7651e9b2; log SHA d485a5a5eb5a7a61db5048a44f44227ffe88fe8b6ad954b51b71662f7cb6d0a3 | Synthetic bytes and mocked admission/hash/ORT; ignored teardown exception after 2-pass summary. |
| Tool-loader census supplemental report | docs/audits/2027-v5/evidence/P1B-tool-loader-census-supplemental.json | c7fc3141fdf8ffd1a04fa27fab18a75377f904e17047a6b88cc29fa900fc2e1d | Static census only; review-required, no pass claim. |

## Other in-flight code evidence

- app/roop/backend_manager.py SHA-256 935ba62069fd3094edc3a4196d8034b6881b99c2a113a1988e3741812c6b512a: TensorRT requires detected CUDA device and at least 7 GiB. Agent reported git diff --check clean; no tests run.
- app/tests/test_detector_failure_visibility.py SHA-256 efc44798dbcd305ed5fdc46f711769db914573e6741d4bd7acb0658f2ce484ae: regression test added for API false-success reporting; not run. Production fix not verified.
- Older P1B safe-suite logs reporting 121 passed / 1 skipped are historical against an earlier source snapshot. They are not current required-command evidence.
- No full suite, 600-frame render, GPU hardware run, held-out media qualification, or final independent release review was run in this checkpoint.

## Agent and dashboard snapshot

At the point of pause, zero child agents were active. Eleven children had been active immediately beforehand. The Codex host exposed at most 20 child slots; Claude Code must query its own actual limit. The local dashboard status file was refreshed as a snapshot, but server/browser reachability was not checked.
