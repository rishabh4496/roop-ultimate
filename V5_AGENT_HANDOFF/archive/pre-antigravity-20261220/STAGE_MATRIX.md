# V5 stage matrix — active manifest order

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

The current accepted prefix is unknown because no whole-prefix validator has run against current bytes. The stored ledger pointer says P1B; the last saved validator output is stale, invalid with 24 issues, and computed P0C. Run the current validator before choosing a stage. Receipt labels alone do not establish acceptance.

| # | Stage | Title | Current status | Receipt |
|---:|---|---|---|---|
| 01 | P0A | Read-only complete repository and behavior audit | Receipt/history exists; current acceptance not re-established | docs/audits/2027-v5/P0A.json |
| 02 | P0B | Baseline capture, conservative hygiene and cleanup | Receipt/history exists; current acceptance not re-established | docs/audits/2027-v5/P0B.json |
| 03 | P0C | Frozen quality/evidence corpus, numerical oracles, stage ledger and independent review | REVALIDATE FIRST: last saved full run invalid and stale | docs/audits/2027-v5/P0C.json |
| 04 | P0D | Reproducible environment, integration contracts, test lanes and release discipline | Receipt/history exists; current acceptance not re-established | docs/audits/2027-v5/P0D.json |
| 05 | P1A | Rights-first supply-chain inventory and Zero-Paid-Dependency policy | Receipt/history exists; current acceptance not re-established | docs/audits/2027-v5/P1A.json |
| 06 | P1B | Content-addressed safe model and dependency acquisition (no secret keys or hidden downloads) | Receipt/history exists; current acceptance not re-established | docs/audits/2027-v5/P1B.json (not accepted) |
| 07 | P1C | Reproducible GitHub-first installer, profile lock, offline bundle and lawful no-fee defaults | Not proven accepted by a current validator run | — |
| 08 | P1D | Versioned source archive and multi-view evidence, without identity-space corruption | Not proven accepted by a current validator run | — |
| 09 | P1E | Non-destructive local migration with audit and recovery | Not proven accepted by a current validator run | — |
| 10 | P1F | Geometry/UV research bridge: qualification first, not mandatory model installation | Not proven accepted by a current validator run | — |
| 11 | P1G | New asset management, review and offline portability handoff | Not proven accepted by a current validator run | — |
| 12 | P2A | Observation protocol, forensic detector baseline, and safe rotation / scale rescue | Not proven accepted by a current validator run | — |
| 13 | P2B | Visibility-qualified alignment and observed-versus-predicted facial geometry | Not proven accepted by a current validator run | — |
| 14 | P2C | Recognition namespaces, target lock, user intent and reacquisition | Not proven accepted by a current validator run | — |
| 15 | P2D | Multi-person, object occlusion, and certified pixel ownership | Not proven accepted by a current validator run | — |
| 16 | P3A | Swapper adapter contract and pose/appearance isolation across all actual models | Not proven accepted by a current validator run | — |
| 17 | P3B | Anti-halo, anti-double-edge and mouth/occluder-safe compositing | Not proven accepted by a current validator run | — |
| 18 | P3C | Qualified engine capability routing and optional cinema / 3D slots | Not proven accepted by a current validator run | — |
| 19 | P4A | Temporal fidelity, shot-aware resets and real target-motion preservation | Not proven accepted by a current validator run | — |
| 20 | P4B | New: Applied-source proof, manual review and failure-aware editorial controls | Not proven accepted by a current validator run | — |
| 21 | P4C | Frozen cross-pillar challenge matrix and evidence lock before acceleration | Not proven accepted by a current validator run | — |
| 22 | P5A | Canonical project/job/selection transactions, truthful state, reliable previews | Not proven accepted by a current validator run | — |
| 23 | P5B | Original offline shell, accessible docking, route completeness and visual foundation | Not proven accepted by a current validator run | — |
| 24 | P5C | All 12 structural workstations and deterministic style deck | Not proven accepted by a current validator run | — |
| 25 | P5D | Kinetic instrumentation, diagnostic sweep, two-step actions and safe motion governor | Not proven accepted by a current validator run | — |
| 26 | P5E | New essential workflow tools: Model Center, Render Observatory, recovery and review desk | Not proven accepted by a current validator run | — |
| 27 | P5F | Independent UI verification, numerical oracles and release handoff | Not proven accepted by a current validator run | — |
| 28 | P6A | Portable project schema, deterministic editor state and headless parity | Not proven accepted by a current validator run | — |
| 29 | P6B | Reliable queue, per-job lifecycle, partial results and recovery ownership | Not proven accepted by a current validator run | — |
| 30 | P6C | New studio review/QC workbench and private human correction workflow | Not proven accepted by a current validator run | — |
| 31 | P6D | Final media semantics before optimization: frame-exact export, audio, color, disclosed provenance | Not proven accepted by a current validator run | — |
| 32 | P7A | Consent scope, data privacy, process isolation and API trust | Not proven accepted by a current validator run | — |
| 33 | P7B | Verifiable synthetic-media disclosure and content binding | Not proven accepted by a current validator run | — |
| 34 | P7C | Transactional update, rollback, SBOM, release manifest and change detection | Not proven accepted by a current validator run | — |
| 35 | P7D | Release-candidate assurance, CI, benchmark provenance and explicit support matrix | Not proven accepted by a current validator run | — |
| 36 | P8A | Hardware capability fingerprint, provider/precision admission, automatic install and pinned profiles | Not proven accepted by a current validator run | — |
| 37 | P8B | Unified byte-budget admission, CPU/GPU overlap and memory-safe resource planner | Not proven accepted by a current validator run | — |
| 38 | P8C | Terminal S1 and S2: lossless-in-decision prescan, active-range scheduling, bounded trajectory prepass | Not proven accepted by a current validator run | — |
| 39 | P8D | Terminal S3: device-resident minimum-copy swap/composite pipeline, parity-locked kernels | Not proven accepted by a current validator run | — |
| 40 | P8E | Sustained performance governor, bottleneck detection, automatic tuning without manual changes | Not proven accepted by a current validator run | — |
| 41 | P8F | Terminal S4: durable segment recovery, heterogeneous dispatch, frame-exact media and final verification | Not proven accepted by a current validator run | — |
| 42 | P8G | Final optimization integration, physical validation and release decision (last stage / no subsequent pillar) | Not proven accepted by a current validator run | — |

Current accepted count: not established. Current next stage: not established. See CURRENT_CHECKPOINT.md and LEDGER_VALIDATION_CURRENT.json.
