# P1A — Rights-first supply-chain inventory and Zero-Paid-Dependency policy

**Disposition:** `PASS_WITH_LIMITS` for inventory and policy scope. The last stable whole-prefix validation accepted P1A at 2026-12-20 04:06 UTC. P1B work has since changed P1A-bound files, so current ledger acceptance remains pending receipt/hash reconciliation and a fresh validator run. P1B is the first unaccepted stage.

**Playbook SHA-256:** `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`  
**Manifest SHA-256:** `04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222`  
**Base SHA:** `0a1581153bab653d8c7257df8d6b3fd2736d8c83`  
**Dependency:** P0D

## Acceptance checks

| Check | Candidate status | Evidence |
|---|---|---|
| P1A-ARTIFACT-RECORDS | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1A-ARTIFACT-RECORDS.json |
| P1A-DEPENDENCY-CLOSURE | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1A-DEPENDENCY-CLOSURE.json |
| P1A-LOADER-CROSSWALK | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1A-LOADER-CROSSWALK.json |
| P1A-STRICT-ADMISSION-NEGATIVES | PASS | docs/audits/2027-v5/evidence/checks/P1A-STRICT-ADMISSION-NEGATIVES.json |
| P1A-RIGHTS-EVIDENCE-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1A-RIGHTS-EVIDENCE-REVIEW.json |

## Current inventory

`app/artifact_registry.json` contains 126 exact-path records: 103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`, zero `STRICT_FREE`, and zero production acquisition URLs. The registry validator and focused tests reject malformed identity/rights fields, fake or contradictory hashes and sizes, duplicate aliases/paths, dangling dependencies, cycles, stale/revoked evidence, unsupported platforms, paid/account-gated or restricted records, and non-exact DFM paths. Coverage includes all 31 FaceEngine zoo names, all nine generic CLIP variants, the active CLIPSeg pipeline dependencies, and the six TensorRT builder download targets.

This is an inventory and policy result. It is not legal clearance, exact local-byte verification, dependency qualification, installation, inference, hardware validation, or proof of a working strict-free swap chain. The strict swapper/recognizer chain remains unavailable for strict release because no complete compatible chain has qualified rights and exact-byte/platform evidence.

## Command evidence

| Required command | Result | Log |
|---|---|---|
| `python -m pytest app/tests/test_model_integrity.py app/tests/test_model_registry_precision.py app/tests/test_new_swap_models.py tests/test_stage2_model_lifecycle.py -q` | exit 0; 105 passed, 1 skipped, 13 subtests; 1 deprecation warning | `evidence/logs/P1A-model-tests-reverified-final-20261220T0630Z.log`, SHA-256 `02d5207567337ead7e9b540b485dd78c87a73ac7bf1e887ca4def1899e7e838e` |
| `git grep -n -E "https?://|conditional_download|hf_hub_download|snapshot_download|torch\.hub|load_state_dict_from_url|from_pretrained|urlretrieve|trust_remote_code|requests\." -- app face_engine portable scripts tools install.js start*.js` | exit 0; 324 matching lines across 96 raw unique paths (95 after excluding generated `app/--help`), manually classified | `evidence/logs/P1A-loader-census-required-current-20261220T035907Z.log`, SHA-256 `166662e08133eb919a2c3d9a1865455864f0d9f81936fe398a8ef6e6354a2713` |

Supplemental checks were rerun in the existing app Python 3.10 environment, offline, without package/model acquisition: artifact registry **19 passed** (`evidence/logs/P1A-registry-closure-tests-current-20261220T034255Z.log`, SHA-256 `dd82a20e962867e7d06fb149fc9f9377abe0f34981e19757be4cf4827e998df9`); DFM adapter **11 passed** (`evidence/logs/P1A-dfm-negative-tests-current-20261220T034255Z.log`, SHA-256 `83bb39a6b37cd83d49817501eb33638256e00356215fc9022729e2e52853ba8e`); DFM UI readiness **3 passed, 16 deselected** (`evidence/logs/P1A-dfm-ui-negative-tests-current-20261220T034400Z.log`, SHA-256 `934e04a55e1493ce6e36b6aad6fb2a6e62b840d178c9e2a562294f3d54017bba`). A combined earlier transcript is preserved as `evidence/logs/P1A-supplemental-current-20261220T033054Z.log`; all of its component commands exited 0. Pytest emitted ignored Windows `pyreadline3` teardown `OSError` messages after two successful summaries; command exit codes remained 0.

## Limits and carry-forward

- MuseTalk snapshot/package closure, KEEP source/checkpoint/package closure, arbitrary Tile Diffusion bundles, and exact runtime/FFmpeg per-platform lock/SBOM remain unresolved and explicitly blocked. `PASS_WITH_LIMITS` here means every discovered route and known dependency edge is mapped or explicitly marked unresolved/blocked; it does not say those blocked closures are qualified.
- The P1A-time crosswalk recorded an unguarded `recognition_registry.py` fetch. P1B has since added an admission-resolved candidate path and tests, but P1B has no receipt and has not passed the current whole-prefix validator. Do not treat that candidate fix as stage acceptance or strict-free model availability.
- `app/roop/utilities.py` mixes P1B downloader/TLS and P1D archive changes; `app/roop/model_integrity.py` mixes P1A admission and P1B acquisition changes. Neither whole file is claimed by this P1A receipt; both remain deferred for ownership/integration work.
- The broader light suite is a baseline repository failure, not P1A evidence: 25 collection errors arise from tracked tests importing source modules absent from the pinned tree. Log: `evidence/logs/P1A-light-suite-current-20261220T032324Z.log`, SHA-256 `e8fb82f500708d9edf7635a48a96fa4c2a27e60c7b162714ab102a0a9e8c4fc0`. Do not describe the suite as green.
- No model or package downloads/installations, model-byte checks, owner-file access, inference, media render, UI/browser acceptance, GPU/hardware validation, commit, or push occurred.

## Progression rule

The V5 playbook says P1A is complete when the inventory and policy are complete; a positive grant is not required for every artifact. The independent reviewer confirmed this inventory-scoped interpretation for the frozen candidate and carried the two remaining closure/enforcement findings to P1B. The final integrated validator result is in `evidence/logs/P1A-prefix-validation-current-20261220T040149Z.log`, SHA-256 `79e8ba0aec92ce3875b54a51e5b6993dbf703168ea33a8f47a4ed884b47624f4`. P1A is accepted; no later stage is accepted.

## Independent review

Reviewer `P1AIndependentReviewer_20261220T0615Z` recommended `PASS_WITH_LIMITS` for inventory/policy scope after checking the refreshed 105-pass required command, current P1A check records and zero `STRICT_FREE` records. The final review is recorded at `evidence/reviews/P1A-independent-review-final-20261220T0615Z.json` with its companion Markdown report. Receipt integration and current whole-prefix validation remain pending. The earlier review remains historical at `evidence/reviews/P1A-independent-review-current-20261220T034500Z.json`. Neither review qualifies exact model bytes, package/runtime closure, model inference, hardware, or release.
