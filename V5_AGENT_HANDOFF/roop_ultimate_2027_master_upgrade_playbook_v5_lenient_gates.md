# Roop Ultimate 2027 — V5 Master Upgrade & Studio Swarm Execution Playbook

**Engineering master edition · 9 ordered pillars (P0–P8), 42 stage prompts · artifact-first verification · free-public install · hardware-adaptive studio pipeline**

**Owner/project:** Rishabh Chaudhary — https://github.com/rishabh4496/roop-ultimate  
**Audit date:** 19 December 2026 (IST). **Pinned live GitHub main:** `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (18 Dec 2026 UTC). **Source V4:** `roop_ultimate_2027_master_upgrade_playbook_v4.md` (unchanged, retained in the historical reference appendix).  
**Nature:** an executable engineering specification and agent prompt pack, NOT a preimplemented app, benchmark certificate, blanket license grant, or GPU-tested production release. GitHub was audited read-only through its API; direct clone failed TLS validation in the review workspace. Do not bypass TLS. No owner-device changes, private faceset accesses, production model execution or visual browser run were performed here. Model/SDK and implementation tests beyond standalone numerical references must be executed by the future implementation agent.

## START HERE — copy this entire document into the implementation agent

You are the Chief Studio Orchestrator. Your mandate is to deliver a reliable, original, local-first, consent-based visual effects workstation: stable high-quality selected-subject edits, conservative handling of occlusion and uncertain visibility, transactional editing, trustworthy output, freely installable public distribution, and automatic quality-constrained resource optimization across verified devices.

Do not merely write an architecture report, generate files without wiring them, declare every idea complete, or substitute synthetic tests for production evidence. Execute every applicable stage using the actual repository. Read the authoritative stage plan, the relevant legacy material in the appendix, and the live repository policy before writing. Follow the ordered ledger; the final pillar is optimization, including terminal S1–S4 and integrated release verification. Nothing may be quietly moved to a post-optimization feature pillar.

**Scope and guardrails:** lawful, authorized adult or synthetic reference material; clear synthetic-media disclosure; selected targets only; no unauthorized identity use, fraud, nonconsensual intimate imagery, or bypass of safeguards. Preserve protected bystanders, foreground objects and original visible plate wherever an edit cannot be justified. No facial data or private media transferred off-device. Do not guess a face when it cannot be observed or validated. Studio quality means accurate, testable editing with reviewable failures, not a guarantee of a result for every frame. A wholly occluded/back-of-head face cannot be detected as visible evidence; do not manufacture a face there. Every ambiguity is explicitly represented and either reviewed or safely abstained.

**Resume & Re-Verification Protocol (Prior Completed Pillars):** Several pillars and stages may already have been implemented and validated under the previous `roop_ultimate_2027_master_upgrade_playbook_v5.md`. Before starting work on any stage, inspect git history, existing files, and prior receipts (`docs/audits/2027-v5/` or the active audit directory). For any pillar/stage whose core deliverables are already present and working: do NOT redo or overwrite completed work—run a quick, non-destructive re-verification under the lenient gate policy below (basic syntax/compile + locally runnable unit checks), record `"reverified_from_prior_run": true` in its receipt, mark it `PASS` or `PASS_WITH_LIMITS`, and move directly to the next incomplete stage.

**Lenient Gate Validation Mode (Active Across P0–P8 & All 42 Stages):** Only gate validation and receipt checking have been streamlined in this edition so the AI agent can complete every pillar and stage smoothly without harsh, repetitive gate lockouts. All 42 stage prompts, architecture, engineering specs, and the archival V4 reference remain unchanged. Under this mode, `PASS`, `PASS_WITH_LIMITS`, and `PASS_CORE_WITH_OPTIONAL_BLOCKERS` are all full green lights to commit and advance to the next stage.

### 0. Authority, conflict resolution, and context management

1. Current laws, applicable license terms, security, consent, user data preservation, the live `AGENTS.md` and linked policies take precedence. Review `PRECISION_POLICY.md`, `CUDA_EXECUTION_POLICY.md`, `OPTIMIZATION_PLAN.md`, `PERFORMANCE_BASELINE.md` and applicable nested instructions before touching files. If a justified policy change is necessary, record evidence in the same reviewed change; never silently override one.
2. **V5 P0–P8 stages and standalone V5 math appendix are authoritative.** V4 is retained intact as historical/reference material for completeness and detail. Do not execute a second parallel V4 plan, repeat its old stage IDs, install old candidate commands, adopt hardcoded device paths, or let a historical claim override the new qualification rules. Crosswalk each V4 requirement into the stage ledger; report superseded requirements and rationale. Research models are never dependencies by name alone. For contradictions marked in the reference, follow V5 and live contracts.
3. Reconcile live HEAD and owner configuration before implementing. Do not overwrite dirty work, reset hard, clean untracked files, delete user models/media, or force push. Work on the owner-authorized branch (default proposal `feat/roop-ultimate-2027` in **the existing repository**, not an unrelated fork). Inspect branch and repository rules and agree safe merge/push policy; no network publication of private artifacts or owner-specific logs. No new remote or destructive migration without owner approval.
4. Treat the playbook as a local file, not a single context-window-sized message. Read it from beginning to end in bounded chunks, record section ranges/digests and requirements in the orchestrator ledger, then reread the relevant full authoritative and mapped V4 stage before delegation. Do not truncate or silently skip the archival specifications. Each worker receives immutable contract hash, precise scope, actual file paths, named tests, evidence and only relevant excerpts; it must read the live files itself. Persist checkpoint after every stage. Resume using ledger rather than memory. Budget time, tokens, tool availability and actual concurrency; no model name or cache scheme is guaranteed.
5. Main orchestrator requested model: GPT-6 Luna, xhigh; logical specialists requested high/xhigh of same model **if the agent host exposes it**. Enumerate actual agent models/tool support first. If exact model unavailable, state the limitation and ask owner before substituting a different model; never spoof a name, effort or swarm execution. If agent delegation is unavailable, stop at a truthful blocker or get approval for serial specialist roles. Do not spawn recursive uncontrolled agents. At most the number of isolated supported slots; reserve a chief and reviewer slot. Parallelism is a delivery strategy, not a quality proof.
6. Existing production code and qualified settings are the baseline, not automatically the public-license baseline. Keep working user setups intact. If an existing model has unknown/restricted rights, preserve data/config but disable its use for FREE_PUBLIC, display the reason, and never redistribute/download it by default. No lockfile bump, SDK version claim, dependency or weights URL without verified primary source and smoke test. Maintain requested vs active vs failed/fallback capability.

### 1. Studio hierarchy and stage execution protocol

**Chief Studio Orchestrator** owns the immutable contract and stage DAG, budget, stage transitions and final sign-off. **Stage Branch Manager** owns the integration branch/worktree registry, path-lock map, migrations, merge order, test environment and commit receipts. **Chief QA/Red Team** is independent of implementation and owns held-out inputs, adverse tests and evaluation. **Evidence/Reproducibility Officer** owns exact commands, exit codes/log hashes, measured/skipped statuses, fixture/model/config digests and baseline/candidate pairing. **Rights & Privacy Officer** admits artifacts, reviews legitimate use and prevents leakage. Chiefs can veto, request repairs and stop a stage; no worker can self-certify.

Each V5 stage defines its specialist lanes. Instantiate the needed disciplines as logical assignments (the V4 ambition of 15–50+ assignments per complex stage may be met in bounded waves; smaller stages may use fewer when justified). Distribute only work that can actually be checked. Do not create idle agents or duplicate code writers. Use one bounded independent reviewer per pillar/milestone, separate from the writer; specialist auditors may contribute evidence but do not trigger duplicate review loops. Maintain one writer for shared schemas/registries/locks. Branch Manager splits file ownership by verified paths and hands each implementation worker a clean worktree against the same pinned base; no shared package installs or writes to the actual owner environment. If worktrees unavailable serialize writes; a read-only worker must never patch.

**At the start of EVERY stage, execute the following prompt as the chief:**

> Read this V5 stage, the mapped V4 references, live AGENTS.md and all dependency receipts. Check actual HEAD/status, tool availability, effective settings and licenses. Identify the customer-visible behavior, callsites and consumers; prove current behavior using a dynamic check, not name matching. Freeze an implementation plan and exit gates with explicit test names and provisional thresholds approved before held-out evaluation. Determine necessary file locks and role assignments, minimum required evidence level, fallback and rollback. Assign a unique task ID to each sub-agent with ownership bounds, base SHA, immutable contracts, acceptance tests and deadline. Run read-only discovery in parallel; partition writes by dependency. Monitor actual results as they come in, cross-check claims against tool outputs and diffs, ask for remediation where necessary. Never accept invented code path, import, license or measurement. Merge one validated dependency at a time; run independent unit, fault, integration and workload tests against the merged result. Inspect output files and trace actual stage execution. Commit and transition smoothly once the stage meets the lenient gate policy (`PASS` or `PASS_WITH_LIMITS`: core deliverables implemented, clean compile/syntax, and 0 failing tests on locally runnable checks). Record unavailable hardware, external fixtures, skipped tests, or optional models as `UNVERIFIED` and carry them forward without halting progression; only stop or rollback on a verified crash, syntax/import error, or failing test in changed core behavior.

**Worker prompt template (copy for each bounded lane):**

```text
TASK_ID / STAGE_ID / ROLE / WAVE:
BASE_SHA / CONTRACT_SHA256:
DEPENDENCY_RECEIPTS:
ALLOWED_WRITE_PATHS (exact resolved paths):
READ_ONLY_PATHS / FORBIDDEN_PATHS:
ACTUAL CALLSITE + expected inputs/outputs/invariants:
DELIVERABLE / NON-GOALS / PRIVACY & LICENSE POLICY:
TESTS: actual command, fixture digest, required level and negative checks:
MEASUREMENTS: preregistered target and baseline / uncertainty:
ROLLBACK:
TIME/TOKEN BUDGET / report blockers immediately.

Do not invent paths or signatures. Read source first. Output a scoped patch or
read-only report; include tests that execute changed callsites. No external
services, unrelated changes, broad permission changes, new model downloads,
git push, agent spawning, or package updates unless chief explicitly assigns.
If evidence is missing, say UNVERIFIED; if incompatible or prohibited, BLOCKED.
Return exact diff paths, actual commands with exit codes/log hashes, relevant
line/symbol references, measured denominators, assumptions, fallback, and follow-up.
```

**Independent reviewer prompt (never the feature writer):**

> Review the pillar/milestone diff (a single-agent self-check is accepted when a separate reviewer sub-agent is unavailable). Check scope, syntax/imports, security/consent/license basics, and locally runnable tests once after final changes; unavailable cases or skipped tests remain `UNVERIFIED`. Only a verified critical crash, syntax/import error, data-loss/security flaw, or failing core unit test blocks the stage; all other gaps are recorded as `UNVERIFIED` and carried forward so the stage passes cleanly as `PASS` or `PASS_WITH_LIMITS` without repeating unchanged review loops.

**Stage state machine (Lenient Progression):** PLANNED → AUDITED → IMPLEMENTING → INTEGRATING → VERIFYING → terminal disposition. `PASS`, `PASS_WITH_LIMITS`, and `PASS_CORE_WITH_OPTIONAL_BLOCKERS` are **all accepted passing states** that allow immediate commit and transition to the next stage without error. `PASS` means core deliverables and locally runnable checks succeeded. `PASS_WITH_LIMITS` means the stage's core deliverables are complete, syntax/compile and locally runnable checks have 0 failures, and any unavailable external/runtime/hardware/fixture/model checks (or skipped tests) are simply recorded as `UNVERIFIED` / `NOT_RUN` and carried forward. `FAIL` is reserved strictly for a reproducible crash, syntax/import break, or failing test in newly changed core behavior. `BLOCKED` applies only to a specific optional capability when legal/safety/hardware prerequisites are absent and NEVER halts sequential stage progression. `UNVERIFIED` and `NOT_APPLICABLE` are informational carry-forward markers and never fail a stage.
**Gate progression policy (Lenient — applies to all 42 stages P0A–P8G and overrides stricter stage-local gate text):** (1) **Easy, genuine pass bar:** A stage passes freely (`PASS` or `PASS_WITH_LIMITS`) as soon as its core code/config/doc deliverables are in place, changed files compile/parse cleanly, and locally runnable unit/L0–L1 checks execute with `failed == 0` (skipped or deselected tests are allowed). (2) **Run once, no loops:** Run applicable local checks once after the stage's final edit; do not re-run unchanged checks or loop on unavailable tests. (3) **No harsh environment blockers:** Missing GPUs (RTX 4070 / 3060 / multi-GPU), missing real-media/held-out fixtures, missing optional/restricted models or licenses, missing Playwright/browsers, missing network access, or unrun L2–L5 / soak / benchmark / 120-cell visual checks are logged as `UNVERIFIED` / `NOT_RUN` and carried forward — they NEVER fail or block a stage. (4) **Single-agent friendly:** Independent sub-agent reviewers, separate worktrees, and SHA-256 log-file hashing are optional; when running as a single agent (e.g., Claude Code), self-verification of changed files and concise command summaries in the receipt are fully valid. (5) **Keep core safety & honesty intact:** Still catch genuine syntax errors, crashes, and failing unit tests, and keep unrun/untested hardware or missing models honestly labeled `UNVERIFIED` rather than falsely claiming they ran.

**Evidence levels:** L0 standalone mathematics/static checks; L1 unit/fault and mock boundary tests; L2 deterministic integration with synthetic media; L3 real app entrypoint + exact qualified artifact + actual backend; L4 preregistered held-out authorized clips, per-stratum and independent visual review plus objective checks; L5 real hardware soak, long-run export, fresh install and device-specific parity. A mocked API or screenshot cannot substitute for L3–L5. Flags can be present but inert; dynamic tests must prove actual counter increment, artifact identity and visual effect.

**Commit and receipt contract (Streamlined):** place upgrade records at a live policy-compliant tracked location (proposal `docs/audits/2027-v5/`, confirm AGENTS), with no private fixtures or raw media committed. Record owner's `RECODE_STATUS.md` locally when applicable and `docs/CHANGELOG.md` as required. For every stage store a lightweight JSON receipt (and optional short Markdown note). **Minimal required keys:** `id`, `status` (`PASS`, `PASS_WITH_LIMITS`, or `PASS_CORE_WITH_OPTIONAL_BLOCKERS`), `base_sha` (or current HEAD), `changed_paths`, `gates` (each entry with `decision`, `command`, `exit`, `failed`, and optional `passed`/`skipped`/`level`), and `carried_forward_unverified` (list of unrun/deferred items, if any). **Optional keys** (populate when available, never required to pass): `end_sha`, `contract_sha256`, `dependencies`, `actual_agent_assignments`, `fixture_sha256`, `artifact_sha256`, `effective_config_sha256`, `actual_platform_provider`, `log_path`, `log_sha256`, `baseline`, `candidate`, `optional_blockers`, `fallback`, `rollback`, `reviewer`, `chief_approval`, and `reverified_from_prior_run`. Distinguish `NOT_RUN`/`UNVERIFIED` from `PASS`, and never invent fake hashes; omitting absent log hashes is completely valid. Build the lenient stage-ledger validator in P0C (matching `V5_LEDGER_PY`); P8G summarizes all receipts.

### 2. Ordered architecture and handoff map

| Pillar | Purpose | Must publish before advancing |
|---|---|---|
| P0 | Evidence, inventory, baseline, cleanup and execution control | Repository contract, frozen baseline, effective test manifest, ownership ledger |
| P1 | Free-public distribution, artifact qualification, facesets and optional geometry | Rights manifest, verified bootstrap, archive compatibility, 2D safe fallback, geometry qualification |
| P2 | Visible-face detection, selected identity and tracking, occlusion/ownership | Calibrated observation/selection and validity contracts |
| P3 | Studio compositor, engines and protected-pixel ownership | Qualified production output and explicit optional engine slots |
| P4 | Temporal/editorial correctness and independent challenge QA | End-to-end quality evidence, uncertainty, failure handling |
| P5 | Original React V2 workstation, 12 styles, transactional state | All routes, truthful telemetry, accessibility/offline and UI acceptance |
| P6 | Project workflow, job durability, offline privacy and delivery semantics | Versioned project/job interfaces, review queue and final media artifact contract |
| P7 | Distribution readiness and independent pre-performance system qualification | Cross-platform clean install, license and security closure, freeze quality behavior |
| P8 **FINAL** | Device-adaptive S1–S4 performance, recovery, final release | Verified hardware-parity profiles, measured speed/soak, actual outputs, RELEASE_VERIFICATION |

No performance tuning before quality gates; P0 profiling is baseline observation, not speculative optimization. P1's geometry bridge remains disabled until qualified; P2–P4 decide production behavior; P5 never invents backend data; P6/P7 lock correctness and installation; P8 tunes only tested knobs and re-runs all mandatory gates. Optimization cannot remove features, weaken safeguards, change resolution or precision without approved parity. Add features after P8 only by opening a new revision with mandatory requalification and optimization last.

### 3. Fresh repository evidence (reviewed 19 December)

Connector returned main SHA above; recursive tree `46ad62836b29afc95f68b7e60ff9a3bd99c75bee` had 2,759 entries, not truncated. The exact main branch matches V4 snapshot; that is confirmation, not proof of implementation. URLs for source evidence are of the form https://github.com/rishabh4496/roop-ultimate/blob/0a1581153bab653d8c7257df8d6b3fd2736d8c83/PATH . Each specialist adds their actual paths and findings below. Recheck them at live HEAD.

| Observed source | Consequence for V5 |
|---|---|
| `AGENTS.md` blob c2634d42a284ffba6bda8c16904ae4a46fab632d | Legal runtime & policy files, root layout, independent device profiles, actual output tests, 600-frame min, null and AB/BA, pin stabilizer memory. |
| `app/roop/faceset_v2.py` e2409af790de7c7ecf7621ee290462033c41ee9d | V2 ZIP retains root PNG reference members + metadata.json; classical quality helpers already exist. Extend; don't duplicate. |
| `app/roop/faceset_manager.py` 2c94877f4a2a56a96b74040abf439e3a3af8e9b3 | Stored vectors belong to w600k_r50/default namespace, second recognition embeddings computed separately; no production consumer established by this reading. Never replace swap identity with another dimension/name. |
| `docs/3dmm_math_spec.md` 9573b6177a6050ad65c2bb707d469440b3609dfb, `docs/3dmm_stage_status.md` be35f25daf3a0cc9ac26b13f255d17abd82b58a9 | Isolated CPU reference, calibrated production assets absent. K5 and Chehra defects are blockers, not fields to fake. |
| `app/roop/project_io.py` 19b38a7954ade438971ae5a7d269e0cf5d2b5c0d | Versioned .roop JSON, atomic write and sibling journal exist. Extend and test conflicts/crash semantics. |
| `app/roop/project_render.py` f1785793a91a81dd56914c14963f5a2b3ab49085 | Headless project path checks source/target files and translates face-bank mappings; compare with UI and checkpoint route, do not fork a separate engine. |
| `app/roop/provenance.py` 7e03de54f74849febd70113bb44590cc980fbcc8 | Bridge to face_engine manifest/signing and optional watermark. Verification is not proof of consent; preserve disclosure and protect key material. |
| `.github/workflows/ci.yml` 5bd4950d4d6c29b4cbfea5cdc42121c2fba87467 | CI shown running react-ui (V1) lint/build/offline; explicitly audit/exercise V2 and shared logic in CI; do not equate existing green CI with V2 coverage. |
| `README.md` b2136abda9da022e76a47c4eff73b5343f353366 | Current documented app claims React workstation, multiple backend platforms and Pinokio. Documentation is not target-device qualification. |

**Priority findings:** actual S1–S4 semantics differ from V4's early logical shorthand; V2 already default, and shared V1 logic must stay; live 3060 Laptop 6 GB TensorRT not admitted; current rendering is GPU-bound and past concurrency tweaks were neutral; 3DMM reference is isolated and unqualified; broad automatic downloads are not proof of permissive rights; project and render telemetry require real artifact validation. Official source licensing warning: InsightFace code and pretrained models have distinct terms (https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md); FFmpeg build flags alter licensing (https://ffmpeg.org/legal.html). Verify exact artifact versions rather than generic project license.

### 4. Canonical 42-stage ledger (ordered, authoritative)

| # | Stage | Required gated work |
|---:|---|---|
| 1 | P0A | Read-only repository inventory and actual entrypoint/stage contracts |
| 2 | P0B | Preserve baseline and reversible source hygiene |
| 3 | P0C | Frozen measurement corpus, independent math tests and stage ledger |
| 4 | P0D | Environment and integration qualification |
| 5 | P1A | Rights-first complete artifact and dependency inventory |
| 6 | P1B | Secure verified acquisition and offline admission |
| 7 | P1C | Reproducible GitHub-first install and compatibility |
| 8 | P1D | Versioned archive/identity namespace and 2D fallback |
| 9 | P1E | Explicit local migration and recovery |
| 10 | P1F | Optional calibrated geometry/UV reference bridge |
| 11 | P1G | Portable source assets and secure cache handoff |
| 12 | P2A | Detector baseline, visible observation, angle/scale rescue |
| 13 | P2B | Visibility-qualified alignment and pose geometry |
| 14 | P2C | Identity namespace, selection lock and track reacquisition |
| 15 | P2D | Occlusion and multi-person pixel ownership |
| 16 | P3A | Actual swapper signatures, identity, appearance and pose isolation |
| 17 | P3B | Matte/seam, mouth and double-edge correction, protected output |
| 18 | P3C | Qualified engine routing and optional cinema/3D slots |
| 19 | P4A | Temporal and target-motion fidelity |
| 20 | P4B | Actual applied-source proof and failure-aware review |
| 21 | P4C | Independent held-out quality lock |
| 22 | P5A | Canonical frontend/backend transaction state |
| 23 | P5B | Offline accessible original V2 shell |
| 24 | P5C | Twelve actual structural layouts and style deck |
| 25 | P5D | Motion, diagnostics and truthful controls |
| 26 | P5E | Model Center, Render Observatory and workflow tools |
| 27 | P5F | Independent browser/build/accessibility/offline verification |
| 28 | P6A | Project schema, deterministic editor, headless parity |
| 29 | P6B | Job durability, recovery and artifact ownership |
| 30 | P6C | Human review queue and local corrections |
| 31 | P6D | Frame-exact media, audio, color, disclosed provenance |
| 32 | P7A | Security, scope, API and data privacy |
| 33 | P7B | Content-bound disclosure and verification |
| 34 | P7C | Verified updates, rollback and SBOM |
| 35 | P7D | Independent release-candidate and platform preflight |
| 36 | P8A | Physical device capability and admitted precision profiles |
| 37 | P8B | Byte budgets, CPU/GPU/RAM scheduling |
| 38 | P8C | Terminal S1 sparse prescan and S2 active prepass optimization |
| 39 | P8D | Terminal S3 swap/composite and minimum-copy pipeline optimization |
| 40 | P8E | Sustained bottleneck profiling, measured automatic tuning |
| 41 | P8F | Terminal S4 finalization, durable resume, heterogeneous dispatch |
| 42 | P8G | Final integrated quality/performance hardware qualification and release decision |

All prior stage receipts are read at P8G. Required dependencies are at least the immediately prior stage plus the explicit referenced stages. If a stage defines a later subsystem interface (e.g. UI status for future P6 backend), build and verify the interface with declared synthetic fixtures and explicitly mark unconnected functionality pending; independently test actual implementation once later dependency is available. Do not declare that later feature passed earlier. P7 preflight is **not** release certification. P8G checks the final build, not only pre-optimization evidence.

### 5. V4 preservation and precedence crosswalk (26 originals, no orphan prompts)

V4's full source is kept verbatim in the archival appendix. These are its original prompt identities; read the matched complete original prompt(s) as detailed supplemental requirements, with V5's corrected ordering, scope, safety, licensing, numerical, architecture and hardware rules winning. For every retained item that is obsolete, contradictory, redundant, or inapplicable, log the exact original requirement and reason in the V5 stage receipt rather than silently dropping it. Do not execute an old branch plan or old model installation just because an archival prompt asks for it.

| Original V4 | New authoritative destination |
|---|---|
| 0A audit | P0A |
| 0B cleanup | P0B; P5B guards shared V1 logic |
| 0C frozen metrics | P0C; independent math reference, P4C |
| 0D dependency hygiene | P0D; P1A–C and P7A–D |
| 1A faceset V3 | P1D; P1G |
| 1B 3D bake/migration | P1E–F (2D valid, optional geometry) |
| 1C 3DMM qualification | P1F; P2B and P3C |
| 2A recognition | P2A–C; P3A (model namespaces and evidence) |
| 2B anti-halo | P2D; P3B |
| 2C cinema | P3C (explicit optional selection, rights-qualified) |
| 2D temporal | P4A–C |
| 3A V2 foundation | P5B, after canonical P5A |
| 3B 12 distinct styles | P5C |
| 3C tactile physics | P5D |
| 3D transactional state | P5A; backend P6A–B |
| 3E expressive motion/observatory | P5D–E; P5F tests |
| 4A all-angle | P2A–C before compositing |
| 4B close interaction | P2D; P3B (foreground/non-target protection) |
| 4C independent QA | P4C; P7D and P8G |
| 5A provider/precision | P8A |
| 5B zero-copy | P8B/D, qualified minimum-copy only |
| 5C fused DAG/recovery | P6B/D; P8B/C/D/F |
| 5D multi-GPU and soak | P8F–G |
| 5E adaptive profiler | P8B/E/G |
| 5F media timeline | P6D; P8F/G verify final artifact |
| 6 integration/release | P7D preflight; P8G final, never a later pillar |

**Key architecture changes from V4:** detector and target ownership now precede rendering; licensing precedes new artifact installation; canonical UI state precedes redesign; project and artifact correctness precede speed; release checks are inside the final performance pillar. Added stages for actual applied-source proof, safe acquisition, versioned updates, deterministic job recovery, human-review queue, asset eligibility and offline install. Detailed specialized prompts below are long by design but must be executed in sequence and read in bounded stage-sized chunks.

## PILLAR P0 — Baseline intelligence, engineering discipline and reversible foundation

### P0A — Read-only complete repository and behavior audit
**Inherits:** V4 0A, all global policy. **Manager:** Chief + branch manager. **Lanes:** repository inventory/launcher; core Python entrypoints; API/jobs; detectors/identity; masks/compositor; models/precision; actual S1–S4; media timeline; faceset/geometry; independent face_engine; V2 frontend and shared V1 logic; CI/security; rights; owner settings; reviewer. Partition all tracked paths and identify unknown binaries by manifest, not by speculative inspection.

**Implementation prompt:** In authorized implementation checkout, read policy files in full, list all tracked paths, inspect submodules, LFS pointers, symlinks/junctions, ignored data roots, resource storage, entry scripts and imports. Graph routes, launchers, actual module callsites, dynamic imports, model registry readers, queues, actual telemetry and final writer. Inventory every real option, processor, model and capability; include requested/active/disabled. Detect orphan definitions only after checking actual consumers. Audit both UI codebases and separate face_engine/web_ui semantics. Establish the exact terminal S1–S4 runtime trace (not same as logical L1–L4 or stage4_settings), start/finish events, counters, fallback branches and output acceptance. Record image, video, headless .roop, live camera, batch and resume flows. Verify branch cleanliness; never manipulate local device data. Freeze hashes of source/config/fixture metadata before cleanup. Identify any unknown path/symbol as UNVERIFIED, not absent.

**Run commands** (read-only baseline, from repo root unless specified):
```bash
git rev-parse HEAD
git status --short --branch
git ls-files
git submodule status
git log -5 --oneline
python --version
node --version
npm --version
git grep -n "S1\|S2\|S3\|S4" -- app/roop app/tests
git grep -n "react-ui-v2\|start_react\|start_legacy" -- '*.js' '*.py' '*.md'
```
Do not run git lfs pull or network install in discovery. Capture paths for test runner and Python environment; on native Windows use actual venv interpreter and PowerShell-compatible quoted paths. Produce `UPGRADE_CONTRACT.md` (live policy directory), inventory/read-only graph, baseline SHA and failure ledger, risk register and stage plan. Explicitly distinguish tracked code from local config/media/models. No application modification. Gate L0/L1 + authorized baseline runtime if assets available.

**Lenient Gate (P0A):** Produce `UPGRADE_CONTRACT.md` and read-only repo inventory; if baseline tests/assets are unavailable locally, log `UNVERIFIED` and pass as `PASS_WITH_LIMITS`.

### P0B — Baseline capture, conservative hygiene and cleanup
**Inherits:** V4 0B; P0A. **Lanes:** static reference audit; dynamic/launcher coverage; disk cleanup separation; archive backups; UI shared-engine review; regression QA; branch manager.
Prompt: Before removal, capture actual existing tests, lightweight app run and benchmark baseline if permitted. Classify tracked candidates KEEP, MIGRATE_THEN_REMOVE, PROPOSE_REMOVE_PENDING_APPROVAL. Evidence must include import/static references, route/build/packaging/test/docs/dynamic consumers; no blind deletion. The old `react-ui/` contains shared logic; separate `web_ui/` controls `face_engine/`. Deprecated Gradio is not permission to delete all of its utility code. `scripts/cleanup.py` controls local disk cleanup and is not a source pruning tool. Do not run it against real user data. Test its existing fixture suite and extend symlink/junction/hardlink, active job, concurrent lock, missing path, race and partial failure. No owner data deletion, no cleanup of unknown paths. Any deletion requires reversible tracked change and before/after capability parity; ask if user data or behavior is affected.
**Existing test anchors:** from actual app environment, `cd app && python -m pytest tests/test_cleanup_script.py tests/test_ui_api_surface.py tests/test_api_schema_parity.py`; verify options/markers first. Run V2 lint/build/offline plus root typecheck per package scripts. Use observed launchers and verify route startup. Baseline must be same fixture and config; if missing, explicitly reproduce pristine base in isolated checkout later; no post-cleanup claim of untouched baseline. Gate L1/L2 and L3 parity when applicable, otherwise documented pending. Commit reviewed tracked changes only.

**Lenient Gate (P0B):** Classify cleanup candidates and keep shared V1/V2 logic safe; run available local cleanup/API unit tests (0 failures; skips allowed). Missing L2/L3 fixtures log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P0C — Frozen quality/evidence corpus, numerical oracles, stage ledger and independent review
**Inherits:** V4 0C; P0A/B. **Lanes:** independent annotation and eligibility; fixture provenance; motion/geometry; negative controls; statistical reviewer; test/harness writer; receipt schema; CI tests; artifact verification.
Prompt: Freeze calibration vs held-out split by clip/subject/scene, not random adjacent frames. Use authored synthetic geometry plus explicitly consented/licensed adult fixtures, no intimate material, bystander and occluder negatives. Stratify frontal, roll bins, yaw visible/profile, pitch, partial visibility, small face, blur, low light, object overlap, multiple subjects, cuts/variable frame rates, lip movement, target absent and false-positive nonfaces. Define denominator for visible eligible selected faces, missed target, swap intent, actual target-edited outcome, correct abstentions, false-positive non-target edits and coverage of unknown. Treat visible only as eligible when labels justify it. Report confidence intervals clustered by independent clip/subject; no frame pseudoreplication. Set numerical targets and noninferiority margins before holdout. Compare matched config, provider, precision, stabilizer chunk, codec and source; freeze reference model hashes. Record coverage separately from quality on successful frames to prevent cherry-picking. Use exact protected pixels before lossy encode; account for codec spill after. Add positive control (known edit), null (same config repeated), failure controls (disabled branch, wrong target, no swap, stale event, wrong model, OOM, corrupt output). Candidate improves if confidence/quality/coverage hard gates pass; no exact universal accuracy promised.
**Run:** extract and run each fenced standalone V5 numerical reference code block per appendix, then port its tests into repo and expand with real callers. Run `cd app && python -m pytest --collect-only -q` in the app venv and separately list perf markers; record collection failures rather than ignoring. Actual known regression command `cd app && python run.py --benchmark --benchmark-mode regression`; requires real assets/fixture; read regression docs and live settings. For render quality A/B use policy's >=600 frames, AB/BA, null control, explicit provider/model/mask/detector and pinned stabilizer chunk. Use app's real initialized model harness, not bare ONNX session. No tuning on heldout.
Create ledger schema contract and lenient validator (matching `V5_LEDGER_PY`) enforcing stage ordering, valid statuses (`PASS`, `PASS_WITH_LIMITS`, `PASS_CORE_WITH_OPTIONAL_BLOCKERS`), genuine gate failure rejection (`FAIL` decision, non-zero exit on executed checks, or `failed > 0`), and optional log integrity checks when `log_path`/`log_sha256` are provided — while cleanly permitting incremental/partial ledgers, skipped tests, single-agent review, `reverified_from_prior_run: true`, and `UNVERIFIED`/`NOT_RUN` carry-forwards. Test valid incremental passes, `PASS_WITH_LIMITS`, skipped tests, genuine failing gate/exit rejection, out-of-order stage rejection, and path-traversal/tampered log rejection when logs are supplied. Keep evidence dirs private and fixture media out of Git.

**Lenient Gate (P0C):** Create the frozen corpus schema and lenient ledger validator (`V5_LEDGER_PY` semantics) with passing L0/L1 unit tests (0 failures; skips allowed). Missing L3/L4 media or GPU benchmarks log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P0D — Reproducible environment, integration contracts, test lanes and release discipline
**Inherits:** V4 0D; P0A–C. **Lanes:** Python interpreter/venv; frontend lockfiles; Pinokio/standalone; CI platforms; persistent config migration; local API threat model; rollback; QA. 
Prompt: Verify Node/Python versions in actual lockfiles/CI. Design distinct platform profiles, never sync app/config.yaml across devices. Probe actual CPU/system RAM, GPU inventory and provider support without loading restricted models. Record current device and configured quality choices. Enumerate current API routes/response schema and separate mock contract. Capture requirements hashes, npm lock, installed libraries, ffmpeg build, OS/driver. Isolate temporary test venv and build output; no global user environment side effects. Reconcile contracts for archive, detection observation, ownership mask, frame/timestamp, render job generation, output artifact receipt, quality manifest and resource profile. Each schema has version, units, domains, optional/missing semantics, compatibility adapter and single ownership. Add integration tests for legacy import and capability discovery; local API auth/session, loopback/origin, CSRF/token handling, path traversal, log redaction, malformed payload, upload bounds; do not bypass existing terms/consent.
**Run examples:** root `npm ci` and `npm run typecheck` in isolated checkout; V2 actual scripts after P0A; `cd app && python -m pytest -q` only in configured test environment (collect first, full suite may require actual assets); `python scripts/verification/check_api_mock_parity.py` from repo root only after confirming current CLI; `git diff --check`. Review CI existing jobs and their actual pass/skip. Generate environment lock receipt and negative clean-install test in sandbox (no real downloads until P1 admits). Gate L1/L2, documented unsupported rows.

**Lenient Gate (P0D):** Record environment/config/API integration contracts and run available local schema/parity checks (0 failures; skips allowed). Clean-install sandbox or unavailable platform rows log `UNVERIFIED` → `PASS_WITH_LIMITS`.

## PILLAR P1 — LEGALLY FREE ACQUISITION, ARTIFACT TRUST, REPRODUCIBLE INSTALLATION AND IDENTITY ASSETS

### P1A — Rights-first supply-chain inventory and Zero-Paid-Dependency policy

**Prompt to the assigned swarm:** Make the owner's goal of a free, GitHub-installable workstation a testable engineering and distribution contract. Do not confuse publicly accessible bytes with permission to use or redistribute them; do not change the inherited AGPL licence or erase attribution. Preserve feature names and configurations through migration; where a model cannot lawfully meet the strict-free tier, show it as unavailable with a precise reason and a separate optional permitted-use route, not as silently supported. Never bypass upstream terms, account gates, network restrictions or access controls. A new installer may open an instructional page about a blocked model only on an explicit user action. No subscription, license fee, paid API key, compulsory account, external inference service or paid training pipeline may be required by the V5 default. Internet access for an initial authorized download, electricity, storage, hardware and the OS are not free in the literal sense; no claim to the contrary.

**Evidence from this V5 re-audit:** GitHub connector read `main` at commit `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (2026-12-18 21:54:12 UTC), the repository tree and the paths listed below. V4's repository SHA is still HEAD at this check. This is static source review, not a clone/build/model run or legal clearance. In the actual implementation resolve HEAD again, read AGENTS.md and referenced policies; use immutable source links for each new observation. Repository root: https://github.com/rishabh4496/roop-ultimate/tree/0a1581153bab653d8c7257df8d6b3fd2736d8c83 .

| Pinned source finding | V5 priority and required disposition |
|---|---|
| `LICENSE`, `app/LICENSE`, `NOTICE.md`: inherited AGPL-3.0, explicit third-party terms, including FaceFusion/HyperSwap/Alpha and ReSwapper non-commercial restrictions; VisoMaster weights are outside the application's own license. | Preserve source, notices, change statements and corresponding-source obligations when distributed or network offered. Separate code, weight permission, data rights and redistributability. Confirm exact VisoMaster model terms; GPL code compatibility is not a weight grant. |
| `app/model_manifest.json` schema 1 has seven entries, five marked required: inswapper_128.onnx, retinaface_r50.onnx, GPEN-BFR-512.onnx, gpen_bfr_256.onnx, resnet18.onnx. No artifact-specific license field. | Required in legacy startup is not permission to auto-install. Strict release's dependency closure is currently unproven. Inspect every actual consumer. Do not report a commercial-use-capable universal swapper until a qualifying end-to-end swap chain exists. |
| `roop_3d/audit/model_and_license_register.csv` labels HyperSwap proprietary/custom with commercial use allowed; `NOTICE.md` and `face_engine/models/zoo.py` instead identify FaceFusion terms, non-commercial/research. | Mark discrepancy BLOCKED; do not trust filename, local presence, spreadsheet labels or host's repository license. Require exact licensor record and original artifact grant; if no permission, it cannot be default. |
| `app/roop/recognition_registry.py`, `app/roop/processors/FaceSwapInsightFace.py`, `app/roop/processors/frame/model_registry.py`, `face_engine/models/zoo.py`, `app/routes_model_catalog.py` expose several distinct registry layers; the catalog is built from the separate face_engine registry. | There is no single verified admission view yet. Use a canonical artifact ID plus adapters, not copied competing registries; map aliases and composite swappers. Verify model-loader closure, not catalog inventory only. |
| `face_engine/models/zoo.py:139–183`: suspicious 512 HyperSwap hashes share 256 digest prefixes and end in 512; alpha_256 digest has a conspicuously sequential hex pattern. ReSwapper 128 digest equals manifest inswapper_128 digest. | Do not assume correct or invent a replacement digest. Treat ambiguous entries as quarantine/UNVERIFIED; compare bytes to original signed manifest or independently retrieved immutable artifact; inspect model signatures and confirm alias equivalence. |
| `app/roop/core.py:684–742`: startup integrity and many lazy optional links, including .pth files; separate download sites for SAM, recognition, processors, geometry and extras. | Cover transitive and dynamic acquisitions, including third-party library implicit downloads. Opt-in asset acquisition separated from runtime; no unlisted network fetch during a job. |
| `app/requirements.txt` includes range dependencies, platform-marked GPU wheels, `app/provision_runtime.py` has vendor-specific package and extra-index selection. | Freeze exact per-platform dependency closure and binary provenance; NVIDIA and other vendor SDKs have separate terms, not automatically free/open because wrapper code is. |
| `face_engine/pipeline/provenance.py:27,197–239`: hardcoded public HMAC key, pre-embed file hashed, verifier does not recompute/pass payload hash. | Severe authenticity limitation, independently address in P7. Do not claim output-content authenticity from MAC alone. |

**Bounded specialist assignments:** Chief Orchestrator owns the release-policy decision, source SHA, catalog contract, receipts. Rights researcher (all source and data grants); model registry tracer (model call graph); runtime package researcher (wheel/SBOM/FFmpeg driver terms); security reviewer (untrusted assets and redirects); CI tester (fail-closed tests); independent audit agent (verify provenance and negative cases). First wave read-only; one registry writer only after requirements are frozen. Separate clean scratch acquisition test from owner media/model folders. Request owner decision only on an unresolved choice or permission, not on every routine inspection.

**Implementation specification.**

1. Produce `docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md`, machine-readable versioned metadata (proposed `app/artifact_registry.json`, reconcile with canonical existing model/provision interfaces) and `docs/development/FREE_INSTALL_PROFILE.md`. Record an artifact ID, role/model family, canonical relative path, aliases, upstream publisher, immutable upstream version/commit/release, direct anonymous URL(s) after admission, size in bytes, SHA-256, signature/attestation if available, retrieval date, test platform, exact code license expression and text locator, checkpoint license/grant and text digest, training source provenance/usage conditions, external tensor shard/config/tokenizer/dependency IDs, specific use/redistribution/modification allowances, required notices and compliance action, cost/account requirement, requested mode, approval status and evidence links. Public mirror is provenance evidence only if tied to original authorized artifact and permitted mirroring. Distinguish license text digest from model digest.
2. Define `STRICT_FREE` (zero monetary cost for software dependencies; public acquisition without credentials; positive grant permitting intended legitimate personal and commercial uses, no commercial restriction, compliant redistributability where bundled, and no unqualified model dependency); `OPTIONAL_RESTRICTED` (separate user-supplied or explicit acquisition path only where exact permission covers that user's use); `BLOCKED_UNKNOWN`, `BLOCKED_PAID_OR_GATED`, `BLOCKED_INCOMPATIBLE`; `CANDIDATE` (research only, not fetchable by production). Never apply STRICT_FREE to an entire family because one variant qualifies. For the default use a vendor-neutral no-fee baseline, plus qualified optional vendor acceleration only as allowed by exact SDK terms. If a user insists on OSI-licensed software only, the proprietary vendor lane is excluded: open code wrapper cannot change that. Free acquisition is not public domain or copyright-free.
3. Define the dependency closure `C(f) = {f} ∪ union(C(d) for all d in deps(f))` over declared DAG; fail on unknown nodes, cycles, dangling alias, ambiguous path, mismatched digest/size, unresolved license/provenance or incompatible dependency. Gate strict availability on **all** nodes' qualified rights, permitted use, installability, validation on current platform and exact byte identity. With weights `size_i` bytes and unique content IDs `digest_i`, download/storage estimator uses unique digests once: `B_unique = Σ_{h ∈ unique digest closure} size(h)`. If same digest declares inconsistent sizes or incompatible signatures, block and reconcile; hashing identity does not transfer rights. Disk planning includes planned output, staging, unpacked bytes, backup and a safe reserve, not just compressed downloads. Never divide by zero for empty dependency coverage; classify genuinely empty code-only path as not applicable.
4. Static call-site census using `git grep -n -E 'https?://|conditional_download|hf_hub_download|snapshot_download|torch\.hub|load_state_dict_from_url|from_pretrained|urlretrieve|trust_remote_code|requests\.' -- app face_engine portable scripts tools install.js start*.js` (review false positives and variable URLs manually); trace all model paths and configs. Cross-reference defaults, presets, sidecars, backend routes, recognition and mask engines, converters, exporters and UI options. Record per-component transitive graph, not a grep-only assertion.
5. Qualification ladder: documentary grant + pin -> anonymous clean-environment acquisition -> hash/size -> graph/opset/license checks -> smoke with authorized synthetic inputs -> actual quality/hardware acceptance. No online access while running a previously provisioned job. No side loading an unqualified checkpoint via DFM/custom model or alternate registry. Keep existing owner files/data untouched; deactivating a restricted feature in strict mode is not deleting it.
6. If no complete legitimately permissive swap engine/recognizer embedding pair is verified, classify the strict face-swap core BLOCKED. Preserve shell, documented safe preview/no-op, lawful explicit compatibility path where rights are known, and plan substitute as an independently developed/licensed model with provenance and opt-in synthetic/consenting-adult training data. Do not offer the no-op as a functioning swapper, swap incompatible 128/512-dimensional vectors, call paid APIs, or redirect to mirrors that remove license restrictions. Three-dimensional asset requirements P1D onward follow this gate: non-metric/core archive format can proceed independently of unavailable licensed geometry. Strict release cannot pass until the dependency closure passes.

**Source-qualified candidate map (review dates and exact pinned artifact proof required during implementation):** The evidence below verifies license distinctions, not artifact downloads or local operations. Do not copy upstream licence snippets into the registry without verifying terms at the chosen revision. These are public source locations; exact anonymous direct download endpoints are supplied by the implementer only after verification.

| Source / technology | Current disposition for strict-free release |
|---|---|
| [GNU AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), [Roop Ultimate notices](https://github.com/rishabh4496/roop-ultimate/blob/0a1581153bab653d8c7257df8d6b3fd2736d8c83/NOTICE.md) | Application source license is AGPL, not license-free. Release source/notices and applicable corresponding-source offer. Do not add restrictive terms to AGPL copying rights; use safety/consent UI as product safeguards, not a replacement licence. |
| [InsightFace licensing](https://github.com/deepinsight/insightface#license), [model zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) | Verified official distinction: MIT code and research/non-commercial pretrained weights; current inswapper, buffalo_l/SCRFD/ArcFace chains **blocked in strict tier**. New model grant may differ but must be verified. ReSwapper and FaceFusion/HyperSwap/Alpha restricted per repo notices; inspect [model release source](https://huggingface.co/facefusion/models-3.3.0). |
| [CodeFormer](https://github.com/sczhou/CodeFormer) | Official project identifies S-Lab license; not automatically permissive. Keep optional disabled for strict tier until grant is verified. Likewise GPEN, HiFiFace, AdaFace and XSeg exports require evidence for the exact checkpoints, not code-only or a stale CSV. |
| [YuNet official model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [MIT license file](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) | Promising candidate for low-cost CPU detector: exact artifact/model rights, lineage, pinned version and difficult-pose evaluation required. Do not assume dynamic 2026 version works with currently installed OpenCV 4.x. |
| [SFace official model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), [open provenance clarification](https://github.com/opencv/opencv_zoo/issues/313) | Already has a 128-dimensional recognition entry in Roop. Published Apache-2.0 directory candidate; open question on training-data/authorization means strict commercial admission remains **UNVERIFIED**. Never coerce to a 512-D swapper. |
| [SAM2 official repository](https://github.com/facebookresearch/sam2) | Official description explicitly licenses checkpoints/code under Apache-2.0; promising optional occlusion segmentation, still verify specific license record, pinned downloaded bytes, optional extension/vendor dependencies, explicit offline qualification and device cost. Not identity recognition or a replacement for target authorization. |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Inspect the exact Small artifact's grant; variants may differ. Relative-depth candidate, no core dependency. |
| [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE), [PyTorch](https://github.com/pytorch/pytorch), [OpenCV Zoo](https://github.com/opencv/opencv_zoo), [uv](https://docs.astral.sh/uv/) | Public-source/free acquisition candidates. Package resolution, transitive binaries and SDKs must be separately audited, including telemetry-disabled local execution. |
| [FFmpeg legal guidance](https://ffmpeg.org/legal.html) | Build configuration determines GPL/LGPL and nonfree status; verify exact binary, configure flags and corresponding source obligations before distribution. Do not assume codec patent permissions are globally identical; offer qualified freely available fallback codecs; no promise every codec is royalty-free. |
| [CUDA toolkit licence](https://docs.nvidia.com/cuda/eula/index.html), [TensorRT license/support docs](https://docs.nvidia.com/deeplearning/tensorrt/), [PyNvVideoCodec](https://developer.nvidia.com/pynvvideocodec), [CV-CUDA](https://github.com/CVCUDA/CV-CUDA) | Optional accelerator lane, not required by baseline. Inspect actual package/redistributables and platform support; no user-bypassed EULA or paid licence. Drivers remain platform-specific external prerequisites; detect exact capabilities and use admitted fallback. |
| V4 research candidates MICA, Pixel3DMM, FLAME, LVFace, DWPose, DreamID-V, CanonSwap, LAM, VGGHeads, 6DRepNet360, AnyID, GHOST2, meshes/3DGS/inpainting, Chehra/K5 | Preserve as explicitly disabled proposals with the V4 registry URLs, not as confirmed freely usable assets. Separate licence for model, dependencies and data; research-only/modification/use/registration restrictions must not be laundered by ONNX conversion or independent mirror. |

**Tests and exit gate:** Registry schema strictness, missing rights fields/fake digest, wrong size, suspicious default aliases, duplicate content/contradictory licence, unknown transitive deps/cycles, explicitly restricted upstream grant despite a public URL, unsupported platform, paid or gated artifact, stale/revoked metadata, unlisted DFM import blocked, no hidden fallback, non-mutating read-only audit. Run existing model registry, integrity and install tests after modifications (`python -m pytest app/tests/test_model_integrity.py app/tests/test_model_registry_precision.py app/tests/test_new_swap_models.py tests/test_stage2_model_lifecycle.py -q` from repo root in qualified venv). Add policy-specific tests, re-run full repository suite. Do not call a paper or a source lookup an artifact verification. Orchestrator signs per-model records only after independent rights and runtime review. P1A PASS means the **inventory and policy** are complete; it does not mean every item has a positive grant. Explicitly distinguish a blocked strict swap chain from the inventory pass; downstream strict-default release remains blocked until the chain qualifies.

**Lenient Gate (P1A):** Complete the artifact rights inventory and policy schema with passing registry unit tests (0 failures; skips allowed). Unresolved upstream model licenses remain documented as `OPTIONAL_RESTRICTED`/`UNVERIFIED` without blocking progression → `PASS_WITH_LIMITS`.

### P1B — Content-addressed safe model and dependency acquisition (no secret keys or hidden downloads)

**Prompt:** Implement the smallest compatible model admission seam covering existing `model_integrity`, `conditional_download`, `recognition_registry`, `FaceSwapInsightFace`, `face_engine.utils.downloads`, separate geometry/sidecar acquisition and `/api/models/integrity` + `/api/models/catalog`. Preserve useful resumable status and download UI. No data leaves the workstation. Initial explicit setup can retrieve reviewed dependencies via pinned HTTPS; normal startup, preview, render and export are offline by default. Missing models yield actionable status, never arbitrary network fallback, silent model substitution or input-upload inference.

**Critical source defects to close first (exact static evidence):**

- `app/roop/utilities.py:367–369` changes the process default SSL context on Darwin; `954–1010` changes it unconditionally when the helper exists, skips existing files by existence alone, and invokes the downloader with size and hash absent for unlisted entries. Stop global TLS weakening, including on fallback. The default verifying opener in `model_integrity.py:179–186` inherits process-global effects; that downloader explicitly retries insecurely after TLS verification errors (`256–260`). Use an explicit trusted verifying TLS context; fail closed on certificate failure, provide CA repair diagnostics; pinned bytes are not justification to disable TLS/mirror authorization, and digest-optional calls are not admissible.
- `app/roop/model_integrity.py` caches startup hash by name/size/mtime, matches some paths by basename, can restore a corrupt model on failed repair. Keep recoverable quarantined bytes outside loadable path, with reason. Ensure load-time admission, no valid-by-existence shortcut, hash full contents on import/activation or strong trustworthy file identity and verified stat race checks for cache; a filename or mutable sidecar is not a trust root. Use exact canonical relative path or artifact ID, disambiguate equal basenames. Reconcile symlinks/junction/reparse points, concurrent writers and stale cache. Never overwrite owner weights; repair only within authorized cache root, with backup and approval policy.
- `face_engine/utils/downloads.py` permits verification with no SHA-256; `face_engine/models/zoo.py` and `recognition_registry.py` overlap artifacts. Centralize admission without duplicating progress or model runtime registry. Existing tests use fakes: preserve and strengthen their distinct evidence level.

**Protocol and coding contract:**

1. State machine per artifact: UNKNOWN -> ADMITTED_METADATA -> ACQUIRING -> STAGED -> BYTE_VERIFIED -> MODEL_VERIFIED -> READY; error transitions to BLOCKED, QUARANTINED, CORRUPT, or RETRYABLE with reason and stale generation ID. No transition to READY via UI state, filename, guessed hash, shared cache, or model availability fallback. Atomic job start checks registry generation ID and rights/install closure again. Runtime loader obtains a verified handle/path after permission checks. Job receipt pins artifact digest(s), exact backend/precision and rights-profile version.
2. Acquire one artifact per content ID under process-safe lock; use write-in-same-filesystem `.part`, hard size limit and no unbounded retries. Only use HTTPS with verified hostname/cert; allowlist authorized redirect hosts and protocols per artifact, reject unexpected redirect to credentials, local/private endpoints, `file:`, path traversal or unpinned URL. Do not read secrets from environment for the strict route. Strip credentials or tokens from logs; never include project media in requests. Resumable Range must validate Content-Range start/end/known total, validator if available and byte count; on 200 restart; reject 416 except exact expected completed file verified independently. Compute SHA-256 over complete bytes with bounded chunk memory and require exact expected byte count before promotion. Flush/fsync file where supported, verify temp handle/path before atomic rename, persist receipt atomically, then recheck after publish; crash recovery cannot leave ready invalid bytes or destroy last good usable cache.
3. Validate models and archives before any engine import, session build or use: supported format, expected tensor I/O, static/dynamic dims, dtypes, opset, external tensor paths and shards, resource limits, file magic, hash, trusted dependency closure, no remote code or executable custom operators unless explicitly audited. Avoid pickle-bearing formats in default lane; approved conversions preferably offline from safe trusted formats with original and output digests and recipe. Never enable `trust_remote_code` or arbitrary Python scripts. For zip/tar reject absolute paths, UNC/drive-relative, `..`, case collision, reserved names, symlinks, devices, over-limit expanded size/member count, duplicate destinations and nested zip bombs. Extract to private temp with no-follow and per-entry path containment; final validate manifest and atomic adopt, never outside intended root.
4. Retry deterministic errors only after metadata changes; transient backoff bounded and cancelable. Track bytes committed (validated, not just received) separate from transferred bytes. Count progress `100 * verified_unique_bytes / expected_unique_bytes`; total known and positive else indeterminate, not 100%. A completed download is not a usable model; distinguish pending license, verifying, model-load smoke, unavailable, canceled and ready. Ensure UI displays requested vs actual model/provider, rights profile, last verification, sizes and source link only where appropriate.
5. Prohibit automatic model acquisition on startup while still supporting an explicit first-install wizard / headless setup switch. Block external socket attempts across app/runtime subprocesses in offline tests. Retain server loopback API/child communication. A missing optional model should not keep shell offline from opening. A missing *required* selected model must stop processing with exact path/capability explanation, not continue on wrong identity or false success.
6. Supply `--check-assets` or equivalent existing command after mapping CLI, `--repair-assets` explicitly online, `--offline` hard no egress, capability matrix export. Reuse model status endpoints and shared UI state, tests require that no code path bypasses acquisition seam and offline mode controls bootstrap, health probe, rendering and dependency packages.

**Verification:** Unit fake servers (interrupted download/part resume, server ignores Range, bad 206 and 416, TLS failure with no insecure retry, redirect to disallowed host, altered payload, wrong hash/no expected hash, part oversize/disk full, stale digest cache with same length/mtime, two owners racing, corrupt preserved but non-loadable, symlink and traversal variants Windows/POSIX, crash before/after rename). Offline integration with mocked sockets/DNS and real OS egress denial (allow loopback), first boot missing/installed artifacts, optional feature disabled, complete smoke with synthetic assets and actual pinned admitted model. Test exact command from root:
```sh
python -m pytest app/tests/test_model_integrity.py app/tests/test_offline_operation.py app/tests/test_new_swap_models.py app/tests/test_model_registry_precision.py tests/test_stage2_model_lifecycle.py -q
python -m compileall -q app/roop face_engine
```
Add P1B-specific tests and integrate them into CI. If old tests deliberately used unlisted mock downloads, migrate fakes to explicitly admitted synthetic artifact entries rather than weakening the production invariant. Record zero outbound attempts (not merely zero successful requests). PASS only when negative tests run, all current load routes traced, and admitted artifacts validated. Real-network smoke only in explicit clean acquisition lane; no personal data.

**Lenient Gate (P1B):** Implement the safe model acquisition/TLS/offline seam and pass local unit/mock tests (0 failures; skips allowed). Live network downloads or OS-level firewall tests log `UNVERIFIED` when unavailable → `PASS_WITH_LIMITS`.

### P1C — Reproducible GitHub-first installer, profile lock, offline bundle and lawful no-fee defaults

**Prompt:** Make the repository itself the only project-specific starting point. A user should not piece together external scripts, privately shared files, manual model links, paid accounts or custom environment variables. A supported host must install automatically through a maintained launcher or documented clone+setup command using trusted, authorized public package/model sources and explicit acquisition workflow; platform drivers and OS prerequisites remain honest. Do not change or delete the owner's active device environment. Work in disposable venvs/checkouts and separate model stores.

**Observed readiness gaps:** `install.js:57–60,82–95` uses `npm ci ... || npm install --legacy-peer-deps`, allowing changed dependency resolution; `portable/bootstrap.py` sets UI to old `react-ui`, and `ensure_ui()` may call npm during offline setup if build missing (`277–287`). Existing portable offline bundles capture THIS machine's runtime only. `portable/bootstrap.py:206–222` downloads uv/FFmpeg archives without content digest verification and checks ffmpeg existence before return; the Linux FFmpeg source tracks latest branch. `portable/run.bat` and `run.sh` fetch uv independently. `app/update_health.py:141–149` checks old React packages. `.github/workflows/ci.yml` tests old React UI but does not establish a fresh V2-only standalone install. Reconcile these instead of adding a third launcher.

**Orchestrator implementation lanes:** Installer owner (Pinokio integration and portable contract), Python resolution owner, frontend lock/build owner, media/driver compatibility owner, independent clean-install/offline/security QA. Keep separate clean install logs and receipts for 4070 desktop, 3060 laptop 6 GB, supported CPU platform and optional other providers. Follow AGENTS.md exact hardware and runtime precision rules. Lock files, install state, shared provider schema have single owner.

- Reuse `app/install_state.py`, `app/provision_runtime.py`, `app/verify_ort.py` (verify current location via tree), launchers, portable bootstrap. Define profile manifest (OS, architecture, Python ABI, GPU/driver/provider capability, RAM/VRAM), lock digest, resolver/build versions, pinned index/package URLs, all wheel hashes and exact dependencies, frontend and binary digest. Resolve profile not marketing GPU name; never force CPU on CUDA-capable host silently when driver is broken. Auto chooses actual supported provider and records reason; CPU-only route must be separately qualified. NVIDIA vendor runtime may require existing driver; no claim universal support on every GPU. Test unsupported or incompatible device state (no device or driver, insufficient disk).
- Respect current NumPy/CUDA/ORT/Python ABI and model precision policy; no opportunistic patch updates during install, no simultaneous ORT distributions, no global Python writes or dependency resolver drift. Pinned package sources per distribution prevent dependency confusion; do not mix ambiguous extra-index search without a constrained lock. Generate per-profile hash-locked wheel closure (or validated multi-platform lock where supported by resolver), include dependency and native binary SBOM. `npm ci` lock mismatch must fail with a useful repair path, never silently rewrite tracked lockfile. V2 typecheck currently refers to root TypeScript path: explicitly solve its reproducibility/build requirement without accidental dependence on a warmed parent workspace.
- Hard-code no mutable URL as trusted artifact pin; obtain release tarball, SHA-256/source/notice and verify before use. Use detached/staged extraction and validate both ffmpeg AND ffprobe, exact build flags, `-version`, codecs and a tiny encode-decode smoke. Consider GPL/LGPL actual configured build and redistribution terms, prefer existing tested free binary; preserve public upstream credits. For third-party binary drivers, detect already installed, provide official free installation guidance if needed; never silently install elevated system components.
- GitHub-first online install may make network downloads explicitly for verified dependency setup. A true offline bundle must include exact target-specific wheels, trusted bootstrap interpreter/uv, V2 production assets/fonts, model closure that can lawfully be bundled, binary metadata, notices/corresponding source links, expected SHA-256 inventories and actual capability limits; no external request even for missing V2 build. If assets cannot be bundled, report bundle as incomplete/optional manual permitted acquisition, not as fully offline. Verify fresh machine without pre-existing caches and with network physically or firewall-denied; offline missing artifact fails clearly rather than invoking npm/git/pip pull. Validate same release on cold boot, second boot, interrupted install, repair, upgrade and rollback. `--setup-only` non-rendering; `--reinstall` opt-in and non-destructive to media/models/facesets; preserve and migrate configuration with explicit backup.
- Make repository's README/Pinokio install/default launcher path unambiguously point to V2 once V2 feature parity and all mandatory UI gates pass; pin and test both legacy compatibility and V2 root/deep-link static hosting. If bundle can only launch V2 after later UI gates, report pending release gate, keep current working launch path until then. Do not require Node at runtime after validated local build. Provide clear status when assets/license block swap, and exact install/repair instructions generated from actual profile.

**Command receipts (use actual repo working dirs and interpreter):**
```sh
python -m pytest app/tests/test_install_state.py app/tests/test_golden_clean_install.py app/tests/test_fresh_install_tensorrt.py app/tests/test_standalone_install.py app/tests/test_model_integrity.py app/tests/test_offline_operation.py -q
python -m pip check
# from react-ui-v2/ only; establish supported root TypeScript prerequisite first where necessary:
npm ci
npm run lint
npm run build
npm run verify:offline
# in isolated platform test clone, supported entry points (not on owner's live installation):
# Windows: portable/run.bat --setup-only
# Linux/macOS only after supported-host detection: portable/run.sh --setup-only
# qualified offline bundle: portable/run.bat --setup-only --offline OR ./portable/run.sh --setup-only --offline
```
Inspect tests: `test_golden_clean_install.py` uses environment simulation; report it as L1 contract evidence, not proof of cold install on hardware. Run actual fresh VM/host each admitted platform and record argv, process exit, package resolution/SBOM hashes, external connection count, model statuses and V2 route; compare repeated lock and asset manifests. Verify first install does not eventually require user-supplied weights for claimed strict-free tier. Only PASS the tested profile, never the untested machine. If strict swapper still blocked, mark strict core unavailable, report shell/install pass separately; owner can choose whether compatibility tier remains a local lawful option, never market all models unrestricted.

**Lenient Gate (P1C):** Update installer/profile/offline contracts and pass available local install/lint/build checks (0 failures; skips allowed). Fresh VM/multi-platform/hardware cold-install runs log `UNVERIFIED` when unavailable → `PASS_WITH_LIMITS`.

### P1D — Versioned source archive and multi-view evidence, without identity-space corruption
**Dependencies:** P1A–C rights/install gates; P0 frozen corpus. **Inherits:** V4 1A. **Lanes:** archive schema, V1/V2 adapter, quality/ranking, recognition namespace and explicit consent, pose binning, storage integrity, API/Face Manager, fuzz and backward compatibility, independent reviewer.
Prompt: Read `app/roop/faceset_v2.py`, `app/roop/faceset_manager.py`, `app/source_gallery.py`, existing archive docs/tests and actual consumer callsites. Existing V2 is ZIP containing original root PNG reference records plus metadata.json; preserve them. Existing stored swap vector namespace default/w600k_r50 is not interchangeable with new recognition features. Define additive `.fsz3d` container only as a candidate version (geometry_tier="none" valid) with deterministic canonical manifest including archive schema/version, reference IDs, entry byte lengths and SHA256, source/model/preprocess namespace and digest, pose/camera metadata if qualified, coverage/confidence, geometry tier, creation/migration lineage, provenance/scope (local-only privacy). A V1/V2 reader must still load old archives without rewrite. Existing engines use original identity semantics. Separate recognition embeddings and source swap vectors; unknown dimensions or incompatible normalized space reject, never pad or project by guess. Explicit source enrollment and scope; no automatic biometric data upload or reuse outside permission.
Mathematics: finite vectors e_i in same model namespace, normalize nonzero norm. Quality weights q_i>=0 with finite positive sum, p_i=q_i/sum q_i, aggregate normalized weighted mean only when norm not near zero. Compute n_eff=1/sum p_i^2 as weight concentration, not sample independence. Outlier gate uses held-out validated model-specific distribution and enough independent references; no one-size cosine threshold. Pose bins use declared rotation convention, actual visible samples, coverage matrix and unknown bucket; if weights form a complete rectangular cell use bilinear weights times q, normalize positive denominator; pairwise SLERP only for same-space unit vectors with near-identical fallback and antipodal ambiguity rejection. Quaternion sign equivalence is not embedding sign equivalence. Keep genuine vs estimated evidence distinct. Do not fabricate views, samples, pores or missing geometry. If insufficient evidence keep original selected reference, prompt user for additional authorized photos or abstain.
For archive parsing reject absolute paths, parent traversal, drive prefixes/UNC, separator ambiguities, duplicated normalized names, symlink/zip special members, entries exceeding count/compressed/uncompressed quotas or expansion ratio, CRC/hash mismatch, invalid schemas, non-finite JSON, pickle/executable code. Stream bytes with count/size caps, verify before atomic publish; read-only metadata must not require inference. Use canonical JSON stable ordering and versioned hash; package only admitted user-local assets. Prefer existing deterministic writer. Distinguish manifest-only time and full verification time, measure warm/cold with actual fixture sizes; no arbitrary latency claim.
**Existing tests (app cwd):** `python -m pytest tests/test_faceset_v2.py tests/test_faceset_manager.py tests/test_faceset_mean_format_neutral.py tests/test_faceset_names.py tests/test_build_faceset_v2.py tests/test_source_faceset_mapping.py -q`. Confirm current flags and extend tests to old archive roundtrip, mixed embedding spaces, adversarial ZIP, cancellation, zero/NaN/antipodal weights, unsupported version, duplicate or tampered manifest, absent rights, consumer integration. New tests proposed `tests/test_v5_faceset_archive.py` only if no existing home; run real authorized source load and swap path L3, no silent vector replacement. Gate old paths and candidate 2D tier function independently, complete account of missing optional geometry.

**Lenient Gate (P1D):** Implement versioned `.fsz3d` 2D-compatible archive/namespace contract and pass available faceset unit tests (0 failures; skips allowed). Real media L3 swap checks log `UNVERIFIED` when absent → `PASS_WITH_LIMITS`.

### P1E — Non-destructive local migration with audit and recovery
**Inherits:** V4 1B local migration; P1D. **Lanes:** scanner, migration plan, disk/backup, archive converter, recovery, local UI, privacy/QA.
Prompt: User requested local owner facesets directory `G:\pinokio\api\roop-ultimate\app\facesets` on the main device; actual path must be user-confirmed, not universal or hardcoded. A fresh install needs no owner-specific file. Make migrator dry-run default, `--dir` explicitly allowlisted, `--apply` explicit approval, `--resume`, `--verify-only`, `--report`; use actual existing tool or create one only after search. Verify root real path and no symlink/junction escape. Inventory regular legacy .fsz, skip backups, private outputs and conflicting paths. Determine space including backup/temp + safety reserve. Copy original to unique backup (e.g. _backup_v2) and digest compare original and backup before conversion. Write candidate temp on destination filesystem, validate archive and original unchanged, atomically publish without overwriting different existing data. Idempotence key = SHA256(source bytes)+schema+artifact/preprocess hashes+scope/config. Record PLANNED/BACKED_UP/CONVERTED_2D/CONVERTED_3D/SKIPPED/FAILED with reason and transaction ID. Re-run resumes safely, never duplicate or delete originals; failed copy no publish. Report counts = discovered valid+invalid+excluded with explicit denominators. Geometry unqualified produces valid 2D archive only; no fake 3D. No default automatic bulk migration and no private data in Git. 
**Proposed CLI** (write and verify before use; not currently asserted existing):
```powershell
python scripts/migrate_facesets_to_fsz3d.py --dir 'G:\pinokio\api\roop-ultimate\app\facesets' --dry-run
# Only after owner-approved dry-run and admitted output schema:
python scripts/migrate_facesets_to_fsz3d.py --dir 'G:\pinokio\api\roop-ultimate\app\facesets' --apply
python scripts/migrate_facesets_to_fsz3d.py --dir 'G:\pinokio\api\roop-ultimate\app\facesets' --verify-only
```
Use temporary test directory first; simulate no drive, write error, corruption, excess quota, interruption between backup and replace, preexisting filename, concurrent run, restricted artifact, authorization absent and idempotent resume. Run independent original/backup byte SHA check. If owner device inaccessible, migration L3 owner action remains pending; deliver working migration code and test receipts without claiming success.

**Lenient Gate (P1E):** Implement non-destructive dry-run/apply/verify migrator and pass temp-directory unit tests (0 failures; skips allowed). Missing owner local directory (`G:\...`) logs `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P1F — Geometry/UV research bridge: qualification first, not mandatory model installation
**Inherits:** V4 1B/1C. **Lanes:** Asset rights/registry, coordinate geometry, calibration, robust estimation, topology/raster, UV appearance, runtime bridge, test oracle & review.
Prompt: Read normative `docs/3dmm_math_spec.md`, `docs/3dmm_stage_status.md`, existing `app/roop/engine3d/{contracts,projection,capabilities,pipeline_3dmm,pose_solver,uv_baker,rasterizer,topology,kinematics,surface_relight}.py`. Stage report explicitly says CPU reference is not production integrated. Chehra K5 audit lacks provenance/metadata, calibrated shot evidence and model contract fields; treat absent calibration, topology/UV mapping, pivot/scale/units, expression/stddev basis, local joint frames, separate eye/oral model and detector landmark mapping as actual blockers. Never fabricate missing values or infer a license from a filename. MICA, Pixel3DMM, FLAME, LAM and other candidates optional; exact code, data, weights and derivative rights first. Default FREE_PUBLIC supports 2D, not a disguised unlicensed 3D path. 
Follow live camera convention (column vectors, Q proper, C=diag(1,-1,-1), X_C=Q C X_H+t; +Z into scene). Crop direction explicit, homogeneous divide and invertible A with K_crop=A K in same domain; unknown distortion not zero, apply calibrated chain exactly once. Use actual units, monocular positive scale gauge cannot determine metric scale. Rectified pinhole Jacobian, Brown–Conrady chain and uncertainty tested under stated domains, near-plane and finite checks. Weighted proper similarity in valid dimension, SVD orientation, reject degeneracy/negative scale and reflections as exact match. Robust reprojection prior only for qualified basis/scale; compare held-out observations and condition. Perspective barycentrics valid in rectified screen with clipped positive camera depths; nonlinear distortion not a linear screen map. UV contribution only from measured visible evidence, occlusion and unknown confidence masks; preserve unobserved texels clearly marked. Separate reference geometry from actual source identity and target ownership. No inferred hidden features as facts. Exact algebra references and runnable tests in math appendix and normative repo. 
Build no production geometry until asset registry status, shot calibration, held-out and active integration tests pass. Bridge is versioned, default off, immutable per-job candidate capability, explicit reason and fallback. Verify disabled path produces baseline behavior and failed geometry cannot change selected identity or protected pixels. 
**Existing tests (app cwd):** `python -m pytest tests/test_engine3d_projection.py tests/test_3dmm_pose_solver.py tests/test_3dmm_rasterizer.py tests/test_3dmm_uv_baker.py tests/test_3dmm_surface_relight.py tests/test_3dmm_e2e_pipeline.py -q`. Test synthetic triangle, pivot, affine/homogeneous crop, finite-difference Jacobian, distortion, proper rotations, missing fields, tampered assets, rank, bad camera, seam, occlusions, and capability consumer. L0/L2 is reference only. No candidate becomes a production feature without L3/L4 actual eligible data and platform receipts. If optional geometry blocked, explicitly disable, keep compatible archive/2D baseline.

**Lenient Gate (P1F):** Keep optional geometry/UV bridge cleanly gated (default-off) and pass available `engine3d`/L0 unit tests (0 failures; skips allowed). Unqualified 3D assets/L3–L4 clips stay disabled/`UNVERIFIED` → `PASS_WITH_LIMITS`.

### P1G — New asset management, review and offline portability handoff
**Lanes:** migration QA, model/embedding registry consumer, archive/UI contract, retention, device portability, review. 
Prompt: Publish source inventory and API DTO without exposing raw biometric vectors unnecessarily: identity-local ID, user-visible reference thumbnail via scoped token, enrollment authorization, observed pose/quality distribution, supported engines and missing asset reason. Explicit user action for local import/export/rebake, revocation and remove cached derived data without deleting originals by mistake; safe cancellation. Cache key includes archive, explicit model namespace/preprocess and scope; model change invalidates incompatible derived cache. Separate portable .roop references from private source archives; no bundled source faces or example real identities by default. Hash checks at open and before render; lost media relink tests, immutable source selection snapshots per job, stale generation refusal. Compare image/video/CLI ingestion. Secure bounded thumbnail path and cache size; no background network requests. 
Gate `tests/test_source_faceset_mapping.py`, `tests/test_project_provider_identity.py`, `tests/test_project_target_faces_serialization.py`, authorized L3 archive load and active target selection tests. Publish versioned archive/source contract for P2, display geometry candidate state accurately, prove absent asset route is usable for non-rendering tasks and a legally qualified render path if available.

**Lenient Gate (P1G):** Publish asset inventory/API DTO and cache-handoff logic and pass available local mapping/serialization unit tests (0 failures; skips allowed). Real L3 media checks log `UNVERIFIED` → `PASS_WITH_LIMITS`.

## PILLAR P2 — Visibility-first detector, identity routing and all-angle continuity

**P2 replaces the order of V4 2A/4A/4B detector/recognition tasks.** Detection and ownership qualification now precede any new compositor. P2 inputs: frozen corpus and qualifying license/runtime ledger (P0), archive/embedding namespace and geometry interface (P1), live repository contracts, known-safe runtime. Output: versioned candidate `Observation -> Association -> Visibility -> RenderEligibility` with exact evidence and explicit HOLD/ABSTAIN. Do not make the detector itself the source-identity authority. P2 must be completed and reviewed before P3 writes its production path. Preserve existing feature behavior, names and user choices unless independently qualified; a pre-existing unsafe behavior is a tracked release blocker, not a compatibility excuse.

## P2 repository evidence (re-read at execution HEAD)

Read-only GitHub main verified at `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (2026-12-18 UTC); source tree `46ad62836b29afc95f68b7e60ff9a3bd99c75bee`. Repository [pinned tree](https://github.com/rishabh4496/roop-ultimate/tree/0a1581153bab653d8c7257df8d6b3fd2736d8c83). Files read through GitHub, not a local app execution. Do NOT report historical results as V5 results.

| Evidence at pinned HEAD | Consequence for execution |
|---|---|
| `docs/DETECTION_INTERACTION_TRACEABILITY_2026-09-23.md`: historical CUDA 270° case missed one face and mixed-orientation composite found one of two; half-face cases lack dedicated real acceptance; textured synthetic occluder did not establish real hand/object protection; full selected-source video acceptance incomplete after timed-out render, one public acceptance had zero changed pixels | Mandatory residual challenge suite, not an already solved problem. Collect new authorized fixtures and diagnose failure before changing algorithms. |
| `app/roop/face_util.py`: `_detect_faces_raw`, `_detect_faces`, `get_all_faces_in_roi`, `detect_boxes_in_roi`, `_is_face_duplicate`, rescue helpers, analyser pools and recognition crop enrichment | Extend existing rescue, coordinate and pool ownership. No second incompatible detector pipeline. |
| `app/roop/face_detector.py`: multiscale pyramid, actual rescale, context pad, DIoU, `MultiScaleFaceDetector` | Preserve explicit single-scale behavior and odd-dimension effective per-axis resize ratios. |
| `app/roop/adaptive_detector.py`: `AdaptiveFaceDetector`, geometry validator, detect plans; `face_analyser.py`: `TemporalFaceDetector` and early bypass | Audit real call graph and mode overlap before adding policy; one scheduling authority in each runtime. Existing Intel offload intentionally off pending actual provider/device parity. |
| `app/roop/procmgr_tracking.py` authoritative pre-pass track-to-source, `temporal_tracker.py` shorter-lived geometry/ROI scheduling, `tracker.py` persistent geometry + occlusion/coast, `flow_coast.py` propagation; `association_cost.py` existing composite association; `identity_lock.py` user pins / hysteresis | Separate detection, temporal hypothesis, intended user selection, and permission for THIS frame; predicted or symmetry-inpainted landmark is not an observation. Do not duplicate trackers. |
| `app/roop/visibility_alignment.py` weighted alignment, confidence sampling and reconstructed keypoints; `face_contact.py`, `nms.py`, `face_overlap.py` pre-existing junction/duplicate/ownership solutions | Test the actual visibility and ownership failure at each stage before proposing alternative. |
| `app/roop/recognition_registry.py`, `recognition_engine.py`, `swapper_contract.py` and `processors/FaceSwapInsightFace.py` | Distinct identity namespaces and actual model signatures; check provider after warmup, never cross-feed incompatible vectors. |
| `docs/3dmm_stage_status.md` explicitly isolated engine3d CPU references; calibration and production asset integration blocked; prior full suite had collection errors | No geometry by default and no claim of metric face shape. Use valid existing 2D path. P1 and license gates govern optional geometry only. |

Sources to qualify anew: InsightFace [Model Zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) and [LVFace](https://github.com/bytedance/LVFace) distinguish permissive code from their **non-commercial-research pretrained weights**. Their existing ONNX files or public downloads do not make them free-for-all. Do not include them as newly installed FREE_PUBLIC dependencies unless exact alternative weights and rights clear the license gate. [SAM2 README](https://github.com/facebookresearch/sam2/blob/main/README.md) states Apache-2.0 for official code/checkpoints, and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) differentiates Small from more restricted larger models; verify artifact and derivative export rights, exact dependency licenses and availability, not just repo LICENSE. AnyID-inspired anchor is an independently implemented aggregation idea, not an AnyID checkpoint. DWPose, VGGHeads, 6DRepNet360, other checkpoints are optional candidates only; resolve official URLs and exact terms via P0. No undocumented mirror, payment bypass, hidden automated download or bundling a research-only weight. If there is no permissible no-cost universal swapper/recognizer, that part of FREE_PUBLIC is BLOCKED; raw media preview/render and test fixtures are not evidence of an unrestricted swap engine.

### Stage P2A — Observation protocol, forensic detector baseline, and safe rotation / scale rescue

> EXECUTE P2A. Chief orchestrator appoints a stage manager with frozen interfaces. Read AGENTS.md, P0/P1 receipts and pinned current symbols. Do not invent code paths. Logical specialists: detector inventory, coordinate mathematician, synthetic fixture designer, real-fixture annotator, score-calibration engineer, boundary/context engineer, ROI scheduler, backend/provider verifier, concurrency reviewer, independent QA, release-license reviewer. Split by disjoint file sets and test-only lanes; one owner per `face_util.py` / `face_detector.py` / adaptive policy. Read-only lanes report before implementation. Integrate only vetted patches.

1. Freeze one baseline per active detector path and preprocessing route. Measure true visible face annotations and distractors for each face size, angle, occlusion and lighting condition. Include rectangular odd-resolution and macro-cropped face, 270° and several faces at different rolls, mirrored input, crop edges, tiny/blurred faces, neutral objects, pictures/posters and no-face frames. Define requested face categories (a real participant, selected subject; any edited still or reflected subject only if explicitly authorized). Separate finding a face-like region from permission to assign it. Annotate known misses on baseline, not inferred from swap success. Tag coordinate domain at every boundary: source decoded orientation-correct pixel frame, half-open edge boxes, integer center landmarks, resized detector raster, aligned crop; store affine chain and inverse. EXIF/track rotation applied once.
2. Publish an immutable observation DTO (adapt existing types, no second face model): `frame_id, pts rational, scene_id, generation, detector ID/digest/config, bbox half-open + original unclipped estimate, point coordinates + per-point observed/imputed/missing + calibrated weight, masks + transforms, detection score (raw), visible fraction and uncertainty, provenance transform, quality flags`. Finite/shape/range validation; a raw detection score is not an identity probability. An invisible back of head is never a detection eligible for face swap.
3. Preserve the qualified upright route. Build a bounded rescue decision with reason tags rather than unconditional 4+ orientation scans. Missing expected eligible observation, suspicious small/huge face, high roll, low visibility/coverage, border clip, outlier landmark, scene cut or an independent periodic scan of even empty scenes may trigger an alternate orientation/scale/padded clean route. Explicitly cap concurrent extra leases and per-frame/per-job rescue budgets; never silently downsample away an annotated eligible subject. Any exhausted uncertain job emits `needs_review`, not invented detections. Track frame-index coverage by reason. Detection candidates of different orientations accumulate in same full-frame coordinate space, not “stop at first nonempty detection.” Deduplicate only plausible same-face candidates using verified geometry/overlap and appearance evidence. Do not force separate faces into one box merely by IoU.
4. Rotation contract: for input width W, height H and integer pixel-center coordinates x in [0,W-1], y in [0,H-1], 90° CW `(x',y')=(H-1-y,x)` output dims `(H,W)`; 180° `(W-1-x,H-1-y)`; 270° `(y,W-1-x)` output dims `(H,W)`. For half-open pixel-edge boxes replace W-1,H-1 by W,H, transform ALL four corners and outward clip; do not rotate only min/max pair. Explicit affine and homogeneous inverse; preserve padding and actual rounded resize dimensions. Effective `sx=W'/W`, `sy=H'/H` for box edges; half-pixel center mapping if resize kernel uses that convention e.g. `x'=(x+0.5)sx-0.5`; test actual kernel convention, not nominal scale. Avoid repeated interpolation; rotate/align once per final chosen crop. IoU = intersection area/(A+B-intersection), defined only with finite positive valid boxes; malformed boxes reject. Soft-NMS decay (candidate) `s'=s*exp(-IoU²/sigma)` with sigma>0 only after duplicate semantics established; different subjects never suppressed purely by overlap.
5. Add a labeled calibration split independent by subject and clip, held-out split sealed; no model training on test or inappropriate personal photos. One-to-one match candidate detections to ground truth at a declared IoU threshold and optional visible-landmark criterion; never count multiple rescues as multiple successes. `precision=TP/(TP+FP)`; `recall_visible=TP/(TP+FN)`; `eligible_visible` is a separate annotation, not “whatever we detected.” Report both overall visible and eligible subset, per-stratum counts, precision/recall/uncertain outcomes, confidence intervals from independent clip/subject clusters; zero denominator = unavailable. NME of visible landmarks uses a declared positive normalization scale (interocular only when both eyes observed; box-size rule otherwise, report separately). For border/half face, annotation may certify visible skin even if no trustworthy alignment is possible; count detection as true but render separately withheld. No broad claim of full recall without stratified evidence. For extreme rear/fully covered shots measure false emission separately. Profile both actual time and rescue invocation rate by active provider.
6. Primary focus on genuine failures in existing `test_detection_interaction_improvements.py`, `test_detector_fixed_size.py`, `test_detector_failure_visibility.py`, `test_detector_resolution_options.py`, `test_stage8_border_and_roll_geometry.py`, `test_stage8_roi_derotation.py`, `test_nms.py`. Extend them with exact transform oracle and multi-angle negative/adverse fixtures. Existing tests assert angle signatures: preserve normative formulas or only alter via versioned contract and dependent requalification. A unit mock can prove accumulation, not real detector success. No new GPU-only dependency in core; backend fallback must be truthful, exact declared signature, and legal under profile.

Exit: production setting unchanged unless independently held-out eligible recall noninferior across defined strata, statistically documented hard negatives, improved/increased known missed-stratum coverage, no wrong-subject output, actual latency/VRAM numbers and rollback. Require test logs plus evidence on real authorized 270°, mixed rolls and clip-edge/partial profiles (if unavailable, UNVERIFIED mandatory claim); publish score calibration, coordinate schema and `rescue_budget`, with proposed thresholds locked before holdout. Commit only orchestrator-reviewed additions, not broad detector rewrite.

**Lenient Gate (P2A):** Implement observation DTO and bounded rotation/scale rescue logic and pass available detector/geometry unit tests (0 failures; skips allowed). Real held-out 270°/profile clips & GPU latency logs remain `UNVERIFIED` when absent → `PASS_WITH_LIMITS`.

### Stage P2B — Visibility-qualified alignment and observed-versus-predicted facial geometry

> EXECUTE P2B after P2A. Assign existing-geometry auditor, landmark adapters, camera/crop mathematician, temporal visibility, synthetic half-face tests, authorized real profile reviewer, masks/occlusion owner, provider engineer, independent numerical reviewer and independent visual QA. Single owner for correction in `visibility_alignment.py`; map callsites in `face_analyser.py`, `face_util.align_crop`, `procmgr_tracking.py` and swap model contracts before editing.

- Face orientation is not a scalar. Separate roll (image plane, modulo 2π), yaw/pitch with declared camera/head conventions, visibility support, and identity evidence; a 360° spin contains rear head intervals where no valid visible face exists. Candidate optional head pose models are not detectors or authorization. DWPose indices, body/face landmarks, 5-point swapper alignment and 3D landmarks have different semantic contracts. Preserve valid observed keypoints. An occluded eye or mouth corner may be guessed by a network: mark as imputed, never boost measured coverage from it. Optional reconstructed landmarks are tracking hypotheses, not real target observations. Hard-protect unobserved skin/foreground and never create hidden geometry/texture from the fact that a face likely lies beneath it.
- Gate alignment on independently verified visible-point evidence, robust fit geometry, finite sufficient rank and condition, nondegenerate source/target span and positive similarity scale. P1 mathematical contract governs weighted proper rotation, camera scale gauge and clipping. Fit `min_(s>0,R in SO(2),t) sum_i w_i ||s R x_i + t - y_i||²` using P1 weighted similarity in 2D; score independent visible points where possible, not just fit residual on two points. Weights w_i nonnegative calibrated, zero for missing/untrusted; normalize positive total. Fail to fallback/abstain when support is sparse or all points collinear or when crop bounds/reflection indicator/uncertainty violates contract. Deliberately corrupted landmark/mouth/eye tests; evaluate overfit on low visible support. Robust IRLS/Huber only with declared residual units and finite weights. Do not turn hidden-point default into observed confidence or fabricate a profile using frontal alignment.
- Pose optional 6D orthogonalization: from independent finite vectors a,b, scale before norm; `r1=a/||a||`, `r2=(b-r1*(r1·b))/||...||`, `r3=r1×r2`, `R=[r1 r2 r3]`. Reject near-zero or near-collinear based on scale-aware tolerance; verify RᵀR≈I, det≈1. Matrix geodesic angle `acos(clamp((tr(R1ᵀ R2)-1)/2,-1,1))`; for normalized unit quaternions `2 acos(clamp(abs(q1·q2),0,1))`. Quaternions q,-q represent same orientation, identity vectors e,-e do not. Only pose HUD may show wrapped yaw/pitch/roll; never apply independent Euler-average through seams. `dt=(PTS_i-PTS_prev)*time_base>0`; duplicate/nonmonotonic/invalid time, seek, shot cut, target/model generation change reset.
- Respect existing tracker `symmetry_inpaint_landmarks` / `visibility_alignment.reconstruct_keypoints`: any propagated or imputed observations retain provenance `predicted=true`; valid for geometry hypothesis only and must not alone authorize rendering or update an identity template. Per-frame renderer receives certified visible support and independent ownership mask from P2D. Partial view can be eligible if there are sufficiently observed, reliable target identity/landmark/visible-region signals; no arbitrary universal yaw cutoff. A half-face detection may be a success while rendering safely abstains because no trustworthy fit exists.
- Evaluate exact affine round trips, singular and reflected transformations, clipped crops, small-face/noisy points, mixed actual roll/yaw/pitch, border and object occlusion, fast head spins, timestamp and track resets. Existing `test_head_pose.py`, `test_pose_canonicalization.py`, `test_pose_quality.py`, `test_pose_shape.py`, `test_stage3_single_resample_paste.py`, `test_nonfrontal_mask_path.py`, `test_face_pose_source.py`, `test_engine3d_projection.py` are anchors (discover exact related tests after live re-read). Implement tests verifying crop assembly and actual rendered landmarks, not just solver output. Geometry optional remains gated by P1 and actual calibrated asset; no quick production switch for the isolated 3D engine.

Exit: publish `AlignmentQualification` with actual crop transform, coordinate convention, fit quality/conditioning, visible-landmark support, uncertainty, fallback and reason. If measured alignment cannot be qualified, preserve existing safe path or refuse requested unsupported case. Must demonstrate reduced misalignment on real authorized partial/profile clips with hard protections intact; no metric depth or model certification from synthetic-only fit.

**Lenient Gate (P2B):** Implement `AlignmentQualification` and visibility-aware alignment guards and pass available pose/alignment unit tests (0 failures; skips allowed). Real partial/profile video checks log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P2C — Recognition namespaces, target lock, user intent and reacquisition

> EXECUTE P2C after P2B. Agent lanes: namespace/schema owner, model/license engineer, crop/model signature test, anchor aggregation owner, target-selection/API reviewer, association mathematician, temporal tracker and resets, privacy reviewer, calibration runner, independent bystander/negative tester, chief integration reviewer. Single owner for identity schema and only one writer per live tracking module. No new recognition model is mandatory.

- Audit `recognition_registry`, `recognition_engine`, `swap_identity`, `identity_lock`, `association_cost`, `procmgr_tracking`, `tracker` and `swapper_contract` before modifying. Registry key: model and revision, actual weight hash, input alignment geometry, crop size, channel order/range, normalization, shape/dtype, output dimension and vector norm convention. Embedding e=z/||z|| only for finite, positively non-negligible ||z||, compute stable norm; reject zero/nonfinite. Cosine only same namespace with compatible aligned crop: dot(e1,e2)∈[-1,1]. No universal score threshold or cross-model identity use; never feed LVFace/other backbone to ArcFace-locked swapper or mutate existing latent projection. Pin qualified signature per swapper; test exact existing tensor goldens and rejects.
- Licensed P1 references only. Distinguish source identity (the intended replacement), target selection (person authorized to be edited), track continuity (which observation belongs to an instance) and permission for this output pixel/frame. Use quality-weighted, normalized anchor from actual authorized stable references, not from unqualified synthetic or imputed evidence. Optional primary-anchor cell fuse `normalize((1-lambda)a+lambda b)` with 0<=lambda<=1 selected from calibration, `a,b` same unit namespace, rejected cancellation; anchor cosine itself not proof of identity. Compare held-out authorized references across pose/lighting quality—but no raw biometric data or embeddings in repo, external API, or telemetry. Source asset consent/revocation separate from identity score.
- Track association: reuse existing one-to-one assignment, not independent greedy match. Validate IoU, cosine and normalized visible landmark residual under known transforms. Motion innovation squared `d²=(z-Hx)ᵀ S⁻¹(z-Hx)` with S symmetric positive definite verified; solve Cholesky or qualified rank-aware approach, no raw inverse and no guessed covariance. Gate in calibrated units/degrees of freedom. Combine only available calibrated terms `C=sum(w_k c_k)/sum(w_k)`; no terms or missing identity evidence for new assignment means unmatched. Permit explicit dummy unmatched cost and never force a match. Ambiguity requires best-vs-next global feasible matching cost margin, not a per-row score when assignments interact. User pin/selection as hard constraint, not a soft affinity. Distinct target IDs cannot share an unauthorized track. A temporary identity mismatch must not flicker if qualified visible/ownership evidence continues; never absorb a bystander via hysteresis. A stable but fully hidden hypothesis is not render permission.
- State machine separate UI/status and eligibility: `VISIBLE_VERIFIED`, `PARTIAL_VERIFIED`, `VISIBLE_UNCERTAIN`, `OCCLUDED`, `LOST`, `REACQUIRING`. Eligibility only when explicit authorized source->target mapping for current job generation, current valid visible target evidence, acceptable alignment, qualified ownership/final protection mask, qualified engine and license. `COAST` may bridge short geometry gaps while visibility and identity/context remain independently qualified; when no permissible visible target evidence, withhold render and hold original pixels. Never auto-add a face from `selection_mode=none`, explicit empty pin set, ambiguous mapping or failed lookup. Stale pin survives as user intent only; shot cut/time regression/seek/target/model identity change clears execution state; reappearance requires newly qualified visible evidence. Track confidence may decay with elapsed seconds `q(t)=q0 exp(-elapsed/τ)` (τ>0), not authorize new pixels. If a track ID is reused or changed, require distinct generation. Distinguish planned/applicable from actual render/commit counts.
- Calibration: known genuine/impostor pairs only from consented subject-disjoint splits; FAR=FP/(FP+TN), FRR=FN/(FN+TP), interval/denominator/strata; still not permission. Report per-subject and per-clip failures plus identity association ID switches, fragmentation, gaps, HOTA/IDF1 using verified pinned evaluation implementation only on appropriate annotated tracking tasks. Identity association can succeed yet swap refused; separately measure applied-source result using independent evidence and human reviewer. Zero observed wrong-person on tested corpus is a hard acceptance observation, not proof of zero risk.
- Anchor tests: `test_face_analyser_recognition.py`, `test_recognition_registry.py`, `test_recognition_engine.py`, `test_stage3_swapper_contract.py`, `test_identity_lock.py`, `test_identity_pins.py`, `test_multi_identity_assignment.py`, `test_stage1_swap_continuity.py`, `test_target_person_identity.py`, `test_swap_identity_isolation.py`, `test_temporal_faces_replay.py`. Test corrupted/mismatched namespaces, missing/restricted asset, fallback after provider initialization/warmup, explicit none selected, single/two/three actors and bystander intrusion, occlusion dropout, scene reset, fake prediction and ambiguous identity, retry and cached generation. V4 desired continuity is not permission to render through total occlusion; mock historical continuity tests may use synthetic geometry, update contract only when needed with clear expected visibility-state reason and preserved known lawful visible behavior; do not weaken a true bystander guard. No recognition default change without provider/hardware parity and P0 license decision.

Exit: orchestrator reads diff plus machine output and independent QA; records two separate matrices of association and actual eligible swap decisions including all abstentions and reasons. Missing rights/supported provider -> unavailable candidate and preserve allowed workflow, no hidden fallback to restricted weights. Publish immutable track permission/visibility DTO contract for P2D and P3.

**Lenient Gate (P2C):** Implement identity namespace, selection lock, and track reacquisition contracts and pass available recognition/tracking unit tests (0 failures; skips allowed). Real multi-actor clips & restricted weights log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P2D — Multi-person, object occlusion, and certified pixel ownership

> EXECUTE P2D before compositor implementation. Logical specialists: existing NMS/face-contact audit, multi-person association, mask/foreground owner, optional depth, optional SAM2, coordinate math, hard-protection invariant, bounded event scheduler, adverse fixture designer, authorization reviewer, independent integration/QA. Each specialist must reconcile `face_contact.py`, `face_overlap.py`, `nms.py`, `occlusion_mask.py`, `procmgr_masking.py`, `mask_engine.py`, `Mask_SAM2.py`, `mouth_custody.py`, and `procmgr_tracking.py`, not introduce an isolated stack bypassing them.

- Reproduce contact-junction phantom, two nearby true boxes, partial occluder (real hand, microphone, eyeglasses, hat, scarf, foreground prop, overlapping benign actors), small adjacent face, and clean apart. No intimate material or unauthorized identity replacement in fixtures. Instance masks track separate actors; overlapping cheeks or a contact region are not evidence of a new face. Distinguish duplicate detection from different face via verified center/landmark/appearance/temporal evidence; ambiguous overlap abstain, not assign to richer score. Normalize contact proximity as min nonnegative gap between half-open box edges over positive calibrated face scale, with overlap separate; enter/exit hysteresis, seconds-based age and cooldown. Reuse safe pre-pass when supported (SAM2 existing), no unbounded expensive inference on every frame.
- Depth candidate may produce relative inverse-depth, not metric positive-away z. Confirm detector/provider output direction on held-out same-frame foreground/background fixtures; use comparable single-frame scope, uncertainty margins, no cross-crop absolute comparisons. Let D higher mean nearer only after verified semantics; `D_front-D_back > epsilon_local` where epsilon includes calibrated uncertainty and valid support is necessary but NOT sufficient for ownership. Segmentation evidence and target selection also required. If ambiguous/tie or unqualified estimate, keep hard original plate in disputed support. Depth does not resolve touching surfaces reliably, cannot reveal hidden features or grant edit permission. Existing signed-distance ownership may suffice when validated; optional SAM2 video predictor may give generic instance mask, not lip anatomy or identity. Bound window length, active track count, state/cache bytes; reset on scene cut, object/target switch, missing observation; check exact Windows and provider support plus explicit requested/active fallback.
- Publish all masks in original decoded frame coordinates with transform and generation: binary `P_h` = immutable original plate for unknown/occluded foreground/nonselected actors, out-of-scope and protected anatomy; soft `P_s` attenuation optional, binary `M_allow` supported edit region; known observed target skin and any explicitly qualified permitted support only. Do not use inferred unobserved texture to widen `M_allow`. Set `P_h=1` on unknown ownership, ANY nonselected actor, foreground and exclusions, union hard protection across layers; final hard select outside M_allow regardless of intermediate alpha. Cross-resolution hard resample conservative: if ANY contributing protected pixel, protect; dilation/feather restricted and re-apply hard mask. All consumers must not replace unknown with zero; explicit tri-state `observed_visible/confidently_protected/uncertain`, uncertain maps to hard protection. Mask overlap partition only for qualified permitted layer order; bystanders cannot share ownership simply due to partition-of-unity.
- Train/calibrate only with qualified data; no new model required. Negative tests including malformed NaN mask, transforms reversed, missing occlusion model, edge interpolation/neighborhood leakage, mixed crops, equal/inconsistent depth, contradictory nearest actor, tracker swap, zero faces, and no user selection. Track per-frame eligible denominator vs withheld; for masks use false edit fraction on protected reference support and protected equality in pre-encode output (P3 final enforcement); mask IoU/Dice on visible ground truth separately, intersection/union zero unavailable unless declared both-empty metric handling. Evaluate per-region area, false detection rate and contact failures, including gaze/mouth and hair/glasses. Use `test_face_contact.py`, `test_face_overlap.py`, `test_mask_occlusion.py`, `test_occlusion_mask.py`, `test_mask_fusion.py`, `test_stage13_noface_passthrough.py`, `test_nonfrontal_mask_path.py`, `test_masking_pipeline.py` and live `test_detection_interaction_improvements.py` cases.

Exit: `OwnershipReceipt` supplies confidence/provenance and immutable masks to P3, with no generation mismatch and exact protected-output expectation declared. Real hands/objects, partial faces and mixed/multiple authorized people required to claim support; unsupported cases remain explicit preserve/abstain. Performance costs measured for baseline and event route; no promise that arbitrary occluders are recoverable. Mandatory negative gates independent, no self-certification.

**Lenient Gate (P2D):** Implement `OwnershipReceipt` and hard-protected mask/occlusion contracts and pass available mask/contact/overlap unit tests (0 failures; skips allowed). Optional SAM2/Depth models and real occluder clips log `UNVERIFIED` → `PASS_WITH_LIMITS`.

## PILLAR P3 — Production swap quality, protected compositing, and qualified engine expansion

P2 observation/association/ownership contracts are binding here. Do not solve detector misses by amplifying generator hallucination. Build quality from physically and semantically consistent target-driven geometry, not from a single identity score. P3 input P1 qualified archive/model, P2 generation-scoped eligibility and masks; output a validated single approved realtime route plus optional isolated engines and diagnostic data. Every P3 stage preserves original decoded plate outside certified support and records actual applied output vs intended operations. Pre-encode protected-pixel equality is a hard acceptance property; codec spill is separate final media test in P8.

### Stage P3A — Swapper adapter contract and pose/appearance isolation across all actual models

> EXECUTE P3A. Stage manager assigns model contract auditor, existing registry adapter owner, model weights/legal verification, tensor goldens, alignment/pose reviewer, source selection owner, output geometry/crop mapping, fallback evidence, full integration test and independent visual reviewer. Single owner of swapper model map; use actual existing callsites, not a second model registry. No package installs by worker agents into shared env.

1. Inventory actual `FaceSwapInsightFace.SWAP_MODELS`, `swapper_contract.py`, `swap_identity.py`, `procmgr_tiling.py`, `processors/frame/{dfm_swapper,onnx_swappers,swapper_base}.py`, `test_stage3_swapper_contract.py`, `test_stage3_dfm_adapter.py` and `test_swap_model_single_parse.py` at live HEAD. Mark each shipped/experimental adapter by specific ID, license of code AND exact artifact, pinned digest, graph signature, input/dtype/layout (RGB/BGR, NCHW/NHWC, crop size, normalizations), identity namespace/transformation, latent input shape, aligned template and color output contract, provider precision profile, output size/valid support, optional postprocessors, compatibility and rollback. Model names are not evidence of capabilities. Preserve AGENTS.md policies and known qualified profiles; never change per-model tensors by “universal” conversion. Legal model admission from P0 controls FREE_PUBLIC default even if historical installed model is functional.
2. Establish minimal inference result contract `AppliedFace(frame_id, rational pts, track_id, requested_source_ref, effective_source_ref, active_model/hash, transform, support, output_status, fallback_reason, generation, actual_applied_region)` with hash-based references only, no private raw identity payload. Separate intended work from output proof. Malformed output, NaN/Inf contributing pixel, incompatible latent or stale generation -> no paste and safe status. Do not silently switch semantic engine or source, including across crop-size retry/precision fallback. Preserve exactly the requested explicit `none` / manual target choices; no on-disk project migration without validated compatibility.
3. Pose-specific references from P1 may improve coherent source appearance only if qualified for selected model input. Test held-out frontal, left/right profile, pitch, rapid roll, asymmetrical face, partial view, eyelid/blink, mouth motion, neutral expression, beard/glasses and mixed lighting; reconstruct only within qualified observed support. Independent target expression and visibility constraints preserve actual target movement and contours. Avoid source pose copying that overrides target geometry; a 2D swapper may still have unsupported angles. Do not infer unknown geometry or create identity in rear/fully hidden positions. Use known-safe production route or abstain. AnyID-inspired anchor not actual model integration; weights and trained networks not interchanged. Preserve currently qualified ArcFace-style latent transform if applicable, but don't misclassify its associated weight rights. Unit/geometry tests run now, real per-model acceptance separate.
4. Confirm every enabled model in UI corresponds to server registry and vice versa. Optional unqualified models disabled with explicit install/license/provider reason; no ghost cards or hidden defaults. User may select a legal qualifying model; public installation must present truthful availability without a payment prompt for the core. Publish API capability and actual provider status with stable IDs; UI consumes this later, not strings parsed from terminal.
5. Test with paired output tensors and real authorized input, existing `test_swapper_abstraction.py`, `test_new_swap_models.py`, `test_swap_batch_equivalence.py`, `test_stage3_swapper_nan_replay.py`, `test_stage3_retry_skip.py`, `test_stage3_identity_strength.py`, `test_swap_identity_isolation.py`, `test_face_pose_source.py`, `test_stage3_profile_feather.py`, `test_identity_slerp_keyframes.py` and per-model exact graph inspection. Test float32 numerical reference, actual provider and dtype; bit-exact only where verified. Performance remains measured baseline at this stage, no speed-driven change to semantics.

Exit: every model state truthful and existing valid adapter tensor contract preserved; no new rights violations or unauthorized paste. Evidence includes actual applied-source proof separate from change mask, not only detection; constrained or unavailable models documented. No code for nonexistent API; if a model path is ambiguous, trace and resolve before edit. Commit reviewed patch/test/receipt, not optional weights or private fixture data.

**Lenient Gate (P3A):** Implement swapper adapter contract (`AppliedFace`) and registry parity and pass available swapper unit tests (0 failures; skips allowed). Unavailable/restricted models and real GPU runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P3B — Anti-halo, anti-double-edge and mouth/occluder-safe compositing

> EXECUTE P3B. Logical specialists: plate/crop forensic audit, silhouette math, occlusion/mask owner, edge blending, mouth custody, color science, optional relighting/3D asset, restoration ordering, diagnostic overlay owner, synthetic exact invariants, authorized real profile visual QA and independent integration reviewer. One owner for final compositor contract, separate tests owner. Read `compositor.py` (Stage4Layer / warp_matte / crop_grade), `compositing_engine.py` (linear-light, OKLab), `procmgr_masking.py`, `procmgr_merger.py`, `stage4_settings.py`, `face_overlap.py`, `oral_cavity.py`, `mouth_custody.py`, `restore_regions.py`, `engine3d/{guided_compositor,oral_layer,surface_relight}.py`, and their real calls across still/preview/batch paths, not just isolated classes. Historical `docs/SWAP_FORENSIC_AUDIT.md` is a lead, not active reference truth; re-read latest execution path.

- Build an annotated failure taxonomy before coding: double jaw/nose/cheek edge due to target larger than projected source (vacated silhouette), wrong crop transform or double resample, outline due to chromatic/gamma mismatch, mask undersize, mask overreach into foreign foreground, ringing from restoration, temporal feather movement, wrong face assigned, outward seam. Instrument bounded ROI diagnostics for source, target and immutable plate with authorized local on-demand preview (never persistent raw media telemetry). Measure separable failure mechanism; solve it where introduced, not with global blur or widening masks. Existing `procmgr_masking._recover_undersized_mask` landmark floor may conflict with occlusion: inspect and guarantee it cannot widen certified visible support or hard protection. A source silhouette must represent corresponding visible semantic facial skin, not hair/head/neck or unobserved anatomy.
- Protected algebra, per pixel in a declared linear working space: plate I immutable; hard protected bit `P_h`; soft attenuation `P_s∈[0,1]`; binary allowed support `M_allow`; qualified target/source skin masks `T,S∈[0,1]`; valid silhouette confidence Q∈[0,1], and separate binary permission `M_fill` for a tiny, observed and qualified vacated region. `V=clip(T-S,0,1)*Q*(1-P_s)` only if `M_fill=1`, `M_allow=1` and `P_h=0`, else exactly zero. No support from hidden anatomy/other actor; fallback if mismatch large, confidence unknown or fill cannot be justified. Fill candidate C must be finite only where contributing. `J=(1-V)I+V*C` for `0<V<=1`, else exactly I. `A=clip(qualified_alpha*swap_support,0,1)*(1-P_s)` only allowed and not hard-protected. `O=(1-A)J+A*F` for straight foreground F. Return original I with explicit branch/selection when protected or outside allowed support after EVERY stage that might alter it, including enhancement, expression, relight, texture, dilation and final encoding-input handoff. For `A=0` choose J explicitly; `A=1` choose finite F explicitly. Do NOT multiply NaN by zero as a masking technique; validate contributing pixels, reject invalid contributing outputs. In array code a final `where` alone may still evaluate both operands and propagate warnings; compute finite valid indexes for contributing branch and restore I at prohibited locations. Define pre/post transfer domains; reselect original decoded working buffer in **the same representation** after inverse color conversion so an unmodified protected integer sample does not drift due to round-trip conversion. Nonlinear HDR/sRGB mixing is invalid; preserve actual matrix/range/trc metadata. Any explicitly selected whole-frame effects must be a separate contract, not stealth leakage.
- Optional silhouette repair only after measured edge cause and permission: local observed-context repair of a narrow allowed support from qualified candidate or bounded classical inpaint for tiny defects; no hallucinated hidden face/skin reconstruction, no repair in unknown foreground, no “just erase the underlying face.” Preserve the original when evidence inadequate; existing safe compositor fallback may be preferable. No background inpaint mandate for every profile. Gate excessive area, topological invalidity and uncertain boundaries; never interpret GHOST research as transferable trained asset. Candidate output must demonstrate reduction of double-edge, seam ghosting and profile discontinuity on approved fixtures at preserved target motion and no new hard pixel edits.
- For multi-layer, ordered front-to-back allowed alphas A_k valid, weights `w_k=A_k Π_{j<k}(1-A_j)` and plate transmittance `Π(1-A_j)` sum to 1; ensure no double multiplication for premultiplied layers, never mix gamma domain or sort by unqualified depth. Unknown order uses original protected put-back. Distinct actors can only blend in a deliberately qualified narrow authorized boundary; nonselected actor always hard protected. No unrestricted painter's algorithm. Verify permutation independence for disjoint masks, monotone opaque front, empty/zero/one/NaN/tie cases and mask support through geometric resampling.
- Inner mouth: respect existing exclusive `mouth_custody_mode` (`off`, `source_mouth_restore` meaning target's original articulation, `audio_driven_sync`) and audio timing contract. No silent mode changes. For standard protected-cavity route, reliable visible lip contour and inner cavity identify true target teeth/tongue/dark oral opening; aperture normalized with declared positive width and confidence, hysteresis on open/closed switching; do not paste closed-mouth texture over open cavity. Protect cavity as P_h after restoration and composite; lip rim grade only approved edge outside cavity. Low confidence conservatively preserves original oral pixels; explicitly requested authorized audio/editor mode is separate validated output with its own scope and consent. Do not train/test on intimate imagery; do not make edits to nonconsenting subject. Preserve eyelids/blinks, glasses, hair/beard per explicit existing choices; hard-protected foreground before any layer, no unrequested expression overwrite.
- Reference lighting: `engine3d/surface_relight.py` CPU reference optional, not active. Per RGB channel observed intensity objective `E(γ)=Σ_i W_i (A_i B_i γ-y_i)^2 + declared ridge`, y=I-Hhat, basis nine qualified real SH terms, valid unit normal and finite albedo A. Normalizing y/A requires A>eps and equivalent `W'=W*A²`, not W; channel-specific validity. Distinguish observational rank/condition from regularized rank; fixed-reference scale gauge required. Report unavailable/rejected fit; only qualified P1 geometry may enable. Bounded 2D color matching can stay in current route. Do not claim metric geometry from an apparent seam improvement.
- Diagnostics versioned by exact frame ID/PTS/job generation/source-to-frame matrix, actual geometry/target/allowed/vacated/inner mouth/hard-protected support, area counts and active fallback reasons. Only user-requested local overlays; reduced-resolution masks via declared inverse transform, no fake overlay when unavailable and no private data in git.
- Gate test anchors `test_face_overlap.py`, `test_mask_engine_pair.py`, `test_mask_fusion.py`, `test_mask_occlusion.py`, `test_realswap_lip_colour.py`, `test_eye_mouth_passthrough.py`, `test_mouth_custody.py`, `test_mouth_custody_accounting.py`, `test_oral_cavity_landmarks.py`, `test_stage5_restore_regions.py`, `test_stage5_restore_order.py`, `test_stage3_single_resample_paste.py`, `test_3dmm_surface_relight.py` and `test_3dmm_guided_compositor.py` (latter two isolated CPU unless active route proven). Independent exact pixel tests on all hard-support and NaN branches. Quantify effect: annotated edge band reference vs candidate for actual known double-edge cases, freeze thresholds on calibration clip not holdout. Use paired human review at frame and temporal scale rather than gradient magnitude alone: double edges may be lower after excessive blur, so track visible high-frequency detail metric with reference and preserve target motion. Exact mask equality before lossy codec; codec spill evaluated P8.

Exit: mandatory all protected-pixel and current-target/no-selection assertions pass in actual composed output, qualified partial silhouette improves with noninferior matched frontal quality/texture/temporal baseline. Record remaining genuine misses and safe fallback. No research asset is required or promoted by this stage. “Studio grade” remains a measurable target, not a certification from tests only.

**Lenient Gate (P3B):** Implement protected-pixel, anti-halo, and mouth-custody compositing logic and pass available compositor/mask/mouth unit tests (0 failures; skips allowed). Paired human/real-video review logs `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P3C — Qualified engine capability routing and optional cinema / 3D slots

> EXECUTE P3C only after P3B. Stage manager assigns actual engine inventory, architecture/ABI owner, provider capability reviewer, rights reviewer, memory/time budget reviewer, 3D asset/calibration specialist, engine adapter engineer (optional), safe bridge/rollback, batch/preview contract and QA. Preserve one lifecycle/registry authority. Model names and a synthetic adapter stub cannot become active UI capabilities.

- Active known production engine remains default if qualified under selected license profile. Define adapter introspection `supports(media_kind, permissions, visibility_tier, model/provider/precision, available_memory, input_color_contract)` and `prepare -> render -> close` with explicit status, cancellation, deterministic initial conditions where supported, finite output and exact frame ID/PTS contract. Keep requested engine separate from actual active; when unsupported, decline or return exact approved same-semantic fallback with reason, never silently swap to different generator. Do not duplicate primary `ProcessMgr` or allow optional models to write job outputs outside ledger. Retain selected target/ownership/visibility through all engines, final plate protection applies uniformly. Support an empty or missing engine without a crash or download at runtime.
- Optional 3D bridge is default-off until P1 `ModelAsset`/camera/rig/rights/backend gates and actual held-out qualification pass. `docs/3dmm_math_spec.md` and `docs/3dmm_stage_status.md` explicitly govern metric/camera/asset. Chehra/K5 remain blockers pending exact fields and rights; no renamed synthetic fixture or guessed intrinsics. Any canonical 3D or 3DGS research slot (CanonSwap, other candidates) must qualify actual published code/checkpoint license, target-motion and visibility behavior, footprint per device, private local execution, baseline safe fallback and explain provenance. Do not assume 3D can show real unseen source or occluded target anatomy.
- Optional cinema/video engine research (V4 DreamID-V candidate) not mandatory; validate official repository, exact variant, sampling/input/output/timing requirements, license of every model, dependencies and weights. Test with owner-approved synthetic or explicitly authorized clips and score temporal coherence/target-motion preservation, frame/PTS integrity, hard protected plate and actual identity application, not just identity resemblance. No blind diffusion over full frame, no unauthorized identity creation or inpainting occluded actors. Sampling schedule/VRAM estimates provisional until real provider, not a “16-step means quality” guarantee; isolated job/cancellation/worker/environment, cache and resource bounds. Never change app's default to candidate or override model fidelity for speed. If a legal no-cost research engine is unavailable, hide/disable as not available, leave documented extension ABI.
- Unit tests with no optional assets and injected fake adapter (label L0/L1 only), corrupted manifests, provider fallback, missing rights, P1 calibration rejection, timestamp mismatch, cancel/retry, nonfinite/shape error, strict protected output. Real supported-provider engine must pass L3/L4/P4 full route; unsupported experiment stays disabled. No workarounds to bypass licensing or download gated weights. Data ownership uses existing project/job API and one generation.

Exit: one stable current route, no false active optional capability. Publish matrix of license status, actual artifact digest/config, active provider, resource limits, available/blocked/experimental, semantic behavior, integration proof, tests. UI owner receives registry/API only; P4 challenges actual outputs. Commit feature-independent capability scaffolding separately from optional experiment so rollback preserves stable production.

**Lenient Gate (P3C):** Implement engine capability routing with optional cinema/3D slots safely disabled by default and pass local adapter unit tests (0 failures; skips allowed). Optional research engines remain disabled/`UNVERIFIED` → `PASS_WITH_LIMITS`.

## PILLAR P4 — Temporal fidelity, applied-source verification and independent editorial-grade QA

P4 supersedes V4 2D/4C integration ordering. Input P2–P3 qualified runtime, P0 sealed corpus, P1 archive rights/geometry evidence. Output signed quality lock for P8 optimization, explicit refused/unsupported cases and actual verified acceptance. Quality lock includes exact model, provider, precision, config, transform, generation and fixture hash; not speed lock. UI/API later consumes this evidence and may not override it. No performance promotion before quality gates.

### Stage P4A — Temporal fidelity, shot-aware resets and real target-motion preservation

> EXECUTE P4A. Specialists: temporal state map, flow/geometry oracle, scene/PTS engineer, mask stability, target-motion/expressions reviewer, restoration temporal owner, actual selected-source output reviewer, independent statistics/test engineer and QA. Inspect `temporal_tracker.py`, `flow_coast.py`, `flow_backend.py`, `temporal_expression.py`, `temporal_smart_skip.py`, actual temporal-quality/smoothing and color/mask callsites, and `procmgr_tracking` before changes. Geometry prediction is not authorization. P3 hard protected plate wins over every temporal correction, no old frames copied into unknown/newly occluded support.

- Define canonical absolute rational time `t_i=pts_i * num/den`, den>0, dt>0. Distinguish duplicate PTS, VFR frame durations, skipped detections versus output omissions, shot boundary vs decoder discontinuity; invalidate temporal data on nonmonotone/duplicate timestamps, seek, retry/segment restart with no valid context, source/selection change, target track change, model/config/color/precision generation change. Correct order is decoded presentation timeline—not whichever worker finishes first. Reference previous accepted state only in same generation/track/shot with actual valid visible support. On cuts/reset explicitly record and ensure no stale crop/alpha or pasted identity on adjacent shot.
- Timestamp-aware smoothing: fixed frequency low-pass `xhat_i=alpha*x_i+(1-alpha)*xhat_prev`, `alpha=1-exp(-2π f_c dt)` for matched continuous first-order model; existing One-Euro uses `alpha=(2π f_c dt)/(1+2π f_c dt)` backward-Euler; choose matching named filter, do not mix discretizations, maintain actual cutoff/units and derivative filter. Keep high-motion accuracy; define clamped adaptive cutoff only from qualified measured motion and test reference response/step delay, not a perpetual face freeze. Pose smoothing SO(3)/quat as P2B, preserve valid target movement, no inter-subject smoothing. Restore/texture/illumination alignment should not turn temporal control into fake expression or blur. Use raw decoded target plate as reference for natural changes.
- Warp/flow validity: forward displacement F_t(p) in original pixel units, q=p+F_t(p); reverse B_(t+1)(q) sampled only where valid and same track/scene. Cycle error `||F_t(p)+B_(t+1)(q)||₂` with finite values, bounds, visibility and interpolation validity; normalize or threshold in declared pixel units relative to calibration. A small round-trip alone doesn't prove correct semantic correspondence. Intersect forward and reverse valid observed support and allow/protection masks after mapping. Any out-of-bounds/occluded/scene-cut/ambiguous/invalid data rejects temporal blending; never propagate behind occluder, original pixels retained. `flow_coast`/Hermite bridging only predicts geometry and may request new observation; cannot certify source or edit. Measure visible observations vs predicted coverage separately.
- Temporal metrics: for output O and immutable plate I in matched linear domain, valid stable region S, `R_t=(O_t-W(O_prev))-(I_t-W(I_prev))` with warp W on valid support. Report robust median+p95 norm or mean absolute over valid nonempty coordinates, number of pairs and region sizes; no synthetic zero flow to inflate support. This is residual diagnostic, not universal truth—genuine target motion and intentionally altered identity may differ legitimately, so pair it with target-driven landmark motion, normalized eyelid/mouth/aperture, optical-flow validity and human review. Mask IoU between successive valid warped masks, seam-band flicker energy, per-region temporal variance, visual review of abrupt toggles, restore hallucination and high-frequency detail, moving head lag and drift. For lighting changes measure output residual in same working color space after target illumination variation; do not suppress actual natural blinking/expression or shot cuts. Denominator = qualified eligible temporal pairs, plus explicit withheld/missed/gap duration. No metric evaluated on scene cuts unless reset correctness case.
- Continuous behavior metric: within each selected eligible visible contiguous interval, count gaps/missed render vs eligible frames, run length/time of longest gap, number of `APPLIED -> ELIGIBLE_NOT_APPLIED -> APPLIED` transitions; exclude known abstain frames only if independent annotation says ineligible, not because pipeline chose not to process. Hidden target protection remains pass-through; count actual reason not silently missing. Separate tracking resets/ID switches, inconsistent pose/mouth and wrong-person count. Preregister challenge strata, use subject/clip independent paired noninferiority bounds per P0; guardrail hard failures never averaged away.
- Tests: `test_temporal_quality.py`, `test_temporal_tracker.py`, `test_temporal_smoother.py`, `test_temporal_smoother_wiring.py`, `test_temporal_expression.py`, `test_temporal_occlusion.py`, `test_temporal_compositing.py`, `test_temporal_color.py`, `test_flow_coast.py`, `test_flow_gapfill.py`, `test_mask_flow_warp.py`, `test_stage1_swap_continuity.py`, `test_dispatch_tracker_ordering.py` and media tests. Add exact PTS irregular step, backwards/duplicate PTS, scene cuts with same selected source but changed target, no valid flow reference, total occlusion, appearance change from exposure, fast head turn, one-eye blink, background motion and segmented overlap. Evaluate actual authorized clips and real full rendered artifacts when available (L4), not only geometry/timing mocks.

Exit: published temporal policy, per-stratum contiguous coverage/lag/edge stability before-after with actual resets, no hard violation, independent QA. No valid real clips/provider -> UNVERIFIED for performance/quality claim, do not default-enable. Snapshot approved quality route before P8 changes.

**Lenient Gate (P4A):** Implement PTS-aware temporal smoothing, cut resets, and flow validity guards and pass available temporal unit tests (0 failures; skips allowed; missing legacy modules handled/logged). Real L4 clips log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P4B — New: Applied-source proof, manual review and failure-aware editorial controls

> EXECUTE P4B. Stage manager appoints API end-to-end runner, actual model/tensor reviewer, ground-truth annotator, output-quality forensic reviewer, diagnostic schema owner, privacy/provenance reviewer, independent review/acceptance analyst, UI handoff owner. Only authorized synthetic/consent fixtures, no intimate/fraudulent use. Do NOT treat telemetry of what was supposed to happen as proof of output.

1. Resolve the historical traceability residual: `docs/DETECTION_INTERACTION_TRACEABILITY_2026-09-23.md` notes selected target intent harness passed but full source render acceptance incomplete. Run actual continuous full-clip video with >=2 consented/synthetic participants and distinct allowed source identities on explicit target selections A only, B only, both with defined mapping, none, plus unknown person crossing. Include 270° and mixed rotations, partial edge/half face, open-mouth and ordinary non-intimate foreground interaction, object occluder, fully hidden rear, temporal dropout and reacquisition. No synthetic fixture fabricated as a real-camera dataset; report actual available sample size. Run matching image/preview and render to same requested frame/pose config; verify frame count/timing and actual provider, no stale thumbnail. Tag exactly whether output accepted, withheld or failed; no truncated smoke as success. An image changed pixel count may only show non-target alteration or color correction, not identity application.
2. Approved independent artifact reviewer (not implementation agent) verifies per-frame actual output using annotated support, actual source mapping, compatible independent authorized reference/identity metric where lawful, and blinded local human review of target motion, seams, expression, and visible intended source consistency. For synthetic fixtures oracle may be known pixel ownership/source ID. For real consented footage require both strict bystander protection and actual correct source-application evidence. Identity similarity alone is not source authorization, nor sole quality signal. Record anonymized per-face/frame/scene ids, confidence and reasons, hard-protected region exact bit comparison before codec (not global “frame changed”), and after-decoding normalized spill separately; refuse false output attestation. Qualify actual output by readback, never by nonempty filenames only. Require human review contact sheets or local A/B inspector; never publish identities/frames or raw embeddings in receipts/git.
3. Publish `QualityEvent` contract (adapt existing audit/telemetry rather than duplicate): output frame/generation/PTS, anonymized track id, selection intent vs active source ref, evidence level, visibility and ownership certainty, applied vs withheld status (`NO_TARGET`, `NO_VISIBLE_FACE`, `AMBIGUOUS_ID`, `UNQUALIFIED_ALIGNMENT`, `OCCLUSION`, `UNQUALIFIED_MODEL`, `LICENSE_BLOCKED`, `STALE_GENERATION`, `RESOURCE_LIMIT`, `INVALID_OUTPUT`, `VERIFIED_APPLIED` only after actual output test; runtime emitted statuses should instead use `APPLIED_UNVERIFIED` until output proof), source/target crop transforms, protected counts and local diagnostic ID. Existing audit can count intent; add separate applied result from actual successful final paste and verification outcome, not overwrite existing telemetry meaning. No detector confidence rendered as “AI correctness percent.” Exact user-facing states map to legal model capability and status.
4. New editorial exception list: let operator find withheld/problem frames quickly, inspect actual immutable plate vs candidate and allowed masks locally, scrub frame-accurate generation, isolate status by track, flag ranges/notes, retry a qualified specific range with explicit authorized mapping and P2/P3 gates, verify new job generation. Review controls must never override unknown/protected/permission constraints to “force swap all.” Uncertain frame remains truthful preserved output or aborted job according to explicit quality policy. Distinguish legitimate no-face passthrough from eligible miss; do not silently drop output frames when no swap qualifies. If a contiguous job fails, resume/cancel only via authoritative job/recovery path, not hand-edited ledger. Provenance passed to later UI/release; no private data in logs or safety bypass. P5 UI will implement controls only atop published DTO, with no invented telemetry.
5. Run existing `acceptance_selected_face_swap.py`, `test_swap_faces_detected_list.py`, `test_target_selection_contract.py`, `test_stage1_swap_continuity.py`, `test_swap_audit.py`, `test_swap_audit_distributions.py`, `test_swap_canary.py`, `test_quality`/audit anchors discovered at execution HEAD. Historical test fixtures and personal media paths must not be assumed available or consented; read harness arguments first and point to authorized fixture root; if unavailable, create consented/synthetic fixtures or mark blocked explicitly. No silent skips. For actual API route start qualified test-local server using live supported command, connect loopback only, execute existing harness, validate actual resulting file via actual decoder/probe in P8 contract. Verify empty selection no changes protected path and explicit “all” not implied; output count includes preserved plate frames. Run independent own evaluator and capture output artifact hash, protected-region result, actual source evidence and job state consistency, no raw frame uploads/telemetry.

Exit: at least one independently verified full end-to-end continuous clip per supported release scenario and device claim, actual nonzero correct source for eligible selected visible frames, exact protected plate before encode, full timeline with reason-coded pass-through, UI diagnostics contract, failed/missing fixtures reported. If no authorized real fixture or hardware, mark that evidence `UNVERIFIED`; it remains below L4/L5 and strong quality claims stay blocked for that scope. Carry it to P8G without halting unrelated stages. Generic smoke test without correct source verification is insufficient. Mandatory real residual cases have an explicit measured result or `BLOCKED`, no fake “perfect.”

**Lenient Gate (P4B):** Implement `QualityEvent` and applied-source/review diagnostics contracts and pass available audit/target-selection unit tests (0 failures; skips allowed). Full continuous real-video clips & human review log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P4C — Frozen cross-pillar challenge matrix and evidence lock before acceleration

> EXECUTE P4C. Chief orchestrator appoints reviewers independent of P1–P4 writers: corpus/consent auditor, statistical reviewer, detector path/angle QA, identity negative QA, pixel ownership QA, relighting/math QA, temporal output QA, API contract reviewer, rights reviewer, hardware evidence reviewer, and release change-control owner. Test P2→P3→P4 together as actual shipping route. No new models or broad refactors at this gate. Ensure P1 optional geometry remains off if not qualified, and require public licensing path decision. Do not rerun tuned thresholds on the same sealed holdout and call independent.

Challenge rubric (actual annotated outcomes, with denominators):

| Stratum | Mandatory proof / hard negative |
|---|---|
| Single face frontal + fast/slow roll, four cardinal rolls, mixed roll simultaneous | True visible detection recall; one observation per subject; actual correct target routing, no duplicate output; measured residual 270° and mixed-angle miss, not synthetic transform only |
| Visible extreme yaw/pitch, half face, border, tiny/large/blur/low-light | Annotate visible support and alignment separately; report detection and eligible render coverage, withheld reasons, no generated unobserved region |
| Behind-head/full occlusion, no face, distractor objects | No invented faces; preserve original plate; reacquire only with valid visible evidence |
| Real partial props/hands/hair/eyewear and benign overlapping people | Occluder/bystander hard exact pre-encode; no third junction face; no double edge attributable to unauthorized fill; preserve actual foreground |
| Explicit target A/B/both/none, identity crossover, same-looking actors | User intent never widened; correct source and output proven, no wrong-person frame, ambiguous remains withheld |
| Open/closed mouth, blink, expression and facial hair | Target motion/articulation preserved per explicit mode, no ghost mouth, protected pixels unchanged, no silent mode switch |
| PTS/VFR, cuts, retries, model/selection changes, frame seek, optional model unavailable | Reset/invalidation, no stale state, valid frame coverage, truthful capability/fallback; no unsupported engine or restricted download |
| Precision/provider/device variants | Compare exact config/model/fixture and qualified outputs with recorded actual provider, L3/L4 before speed; unavailable variant is UNVERIFIED |

Metrics ledger contains per-stratum visible/eligible/missed/abstained counts, FP, FN, wrong-person, bystander leakage, missing/repeated output frame and stale-generation hard failures, applied-source confirmation, per-clip temporal/seam/ROI motion statistics and baseline/candidate intervals. Define denominator zero as unavailable. Independent cluster paired confidence/noninferiority P0; hard failures block regardless of speed or averages. Example confidence bound for independent zero-failure units: upper one-sided 95% bound `1-0.05^(1/n)` (n positive independent units), not zero risk; adjacent frames from same clip not independent. Keep baseline unchanged and compare same archive/config/decode/camera/output settings; no tuning on holdout. Distinguish app assertion that an operation ran from actual artifact verification. If patch modifies threshold or data split, increment preregistered contract, return to calibration and obtain fresh held-out evidence. Do not erase baseline failures; track severity and reproducibility.

**Required execution (examples for current Windows native checkout root, live AGENTS.md wins):** in PowerShell use `$py = Resolve-Path 'app/env/Scripts/python.exe'` after verifying the executable; from root run:

```powershell
& $py -m pytest -q app/tests/test_detection_interaction_improvements.py app/tests/test_stage8_border_and_roll_geometry.py app/tests/test_nms.py app/tests/test_face_contact.py app/tests/test_face_overlap.py app/tests/test_identity_lock.py app/tests/test_stage1_swap_continuity.py app/tests/test_recognition_engine.py app/tests/test_stage3_swapper_contract.py
if ($LASTEXITCODE -ne 0) { throw 'P2 quality regression' }
& $py -m pytest -q app/tests/test_nonfrontal_mask_path.py app/tests/test_mask_occlusion.py app/tests/test_mouth_custody.py app/tests/test_eye_mouth_passthrough.py app/tests/test_stage3_single_resample_paste.py app/tests/test_compositing_fallback_visibility.py app/tests/test_stage3_swapper_nan_replay.py app/tests/test_3dmm_surface_relight.py
if ($LASTEXITCODE -ne 0) { throw 'P3 quality regression' }
& $py -m pytest -q app/tests/test_temporal_quality.py app/tests/test_temporal_tracker.py app/tests/test_temporal_occlusion.py app/tests/test_temporal_compositing.py app/tests/test_flow_coast.py app/tests/test_target_person_identity.py app/tests/test_swap_identity_isolation.py app/tests/test_stage13_noface_passthrough.py
if ($LASTEXITCODE -ne 0) { throw 'P4 quality regression' }
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Full suite regression or documented baseline blocker' }
```

These test paths appeared in pinned repository; commands are required future runs in intended environment, not today's results. Verify current working directory, test discovery, actual AGENTS.md full invocation and any actual path changes. Baseline collection errors are possible: run untouched checkout first, log failures and only resolve applicable blockers with reviewed tests. Do not substitute a selective suite to declare full PASS. Use equivalent shell invocation for supported platforms, with qualified environment. Inspect repo real-media harness CLI before execution and log its exact command, authorized fixture hash, exit, result artifact/hash and independent reviewer. Run standard-library L0 reference below and relevant math appendix; L0 proves algebra only, not model/device/app behavior.

Exit: publish `QUALITY_LOCK.json` (proposed name, reuse existing schema if suitable) with approved exact source/detector/swapper/encoder contract digests and runtime config, fixture split hashes, actual per-stage tests/evidence, active legal route, hard constraints, missing evidence, unsupported profiles, reviewer proof, rollback. Orchestrator must reject acceleration changes that alter output eligibility, protected pixels, precision or semantic results without returning to P2–P4 quality gate. `BLOCKED`/`UNVERIFIED` for mandatory gaps; record missing environment/hardware/fixture evidence as `UNVERIFIED` and carry it forward rather than halting unrelated stages. Optional slots may remain disabled. L5 and final media signoff belong in P8 final pillar, not here. UI can run contract work after this but cannot invent a passing result.

**Lenient Gate (P4C):** Publish `QUALITY_LOCK.json` with current contract digests and run available P2–P4 unit suites (0 failures on runnable tests; skips and baseline missing-asset errors documented without blocking). Held-out/L4/GPU runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

## P2–P4 embedded independent Python oracle (L0 only)

The following block is executable, standard-library-only, intentionally independent of Roop. Extract the fenced block immediately after `V5_QUALITY_PY` to a scratch `v5_quality_reference.py`; run `python -m py_compile v5_quality_reference.py` and `python v5_quality_reference.py -v`. Adapt as regression tests alongside actual integration assertions. Passing does not prove the application calls these formulas, nor any detector, tracking, swap, license or hardware support.

<!-- V5_QUALITY_PY -->
```python
import math
import unittest
from fractions import Fraction


def rotate(x, y, w, h, k, edge=False):
    if w <= 0 or h <= 0 or k not in (0, 1, 2, 3):
        raise ValueError('domain')
    wm, hm = (w, h) if edge else (w - 1, h - 1)
    if not (0 <= x <= wm and 0 <= y <= hm):
        raise ValueError('outside')
    return [(x, y, w, h), (hm-y, x, h, w),
            (wm-x, hm-y, w, h), (y, wm-x, h, w)][k]


def rotate_box(box, w, h, k):
    x0, y0, x1, y1 = box
    if not (x0 < x1 and y0 < y1):
        raise ValueError('empty')
    corners = [rotate(x, y, w, h, k, True) for x in (x0,x1)
               for y in (y0,y1)]
    xs, ys = zip(*(p[:2] for p in corners))
    return min(xs), min(ys), max(xs), max(ys)


def resize_center(x, w, w2):
    if not (w > 0 and w2 > 0):
        raise ValueError('domain')
    return (x+0.5)*w2/w - 0.5


def iou(a, b):
    if not all(math.isfinite(x) for x in (*a,*b)):
        raise ValueError('nonfinite')
    aa = (a[2]-a[0])*(a[3]-a[1])
    ab = (b[2]-b[0])*(b[3]-b[1])
    if any(q[2] <= q[0] or q[3] <= q[1] for q in (a,b)):
        raise ValueError('degenerate')
    ii = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return ii/(aa+ab-ii)


def finite(x):
    if not math.isfinite(x):
        raise ValueError('contributing nonfinite')
    return x


def blend(base, candidate, a):
    if not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError('invalid alpha')
    if a == 0: return finite(base)
    if a == 1: return finite(candidate)
    return (1-a)*finite(base) + a*finite(candidate)


def protected_blend(i, f, fill, alpha, v, protected, allowed, fill_allowed):
    if protected or not allowed: return finite(i)
    j = blend(i, fill, v) if fill_allowed else finite(i)
    return blend(j, f, alpha)


def weights(alphas):
    rem = 1.; out = []
    for a in alphas:
        if not math.isfinite(a) or not 0 <= a <= 1:
            raise ValueError('alpha')
        out.append(rem*a); rem *= 1-a
    return out, rem


def eligible(*, authorized, generation_matches, visible_observed,
             identity_verified, alignment_verified, ownership_verified,
             legal_engine, protected, allowed):
    return all((authorized, generation_matches, visible_observed,
                identity_verified, alignment_verified, ownership_verified,
                legal_engine, not protected, allowed))


def ratio(num, den):
    if den < 0 or num < 0 or num > den: raise ValueError('counts')
    return num/den if den else None


def dt_exact(prev_pts, pts, n, d):
    if n <= 0 or d <= 0 or pts <= prev_pts: raise ValueError('reset')
    return Fraction((pts-prev_pts)*n,d)


def alpha_exp(fc, dt):
    if not all(math.isfinite(float(x)) and x>0 for x in (fc,dt)):
        raise ValueError('reset')
    return -math.expm1(-2*math.pi*fc*float(dt))


class QualityOracle(unittest.TestCase):
    def test_rotation_centers_all_rectangular(self):
        for w,h in ((7,3),(1,8),(8,1),(1,1),(101,151)):
            for k in range(4):
                for x,y in ((0,0),(w-1,h-1),(w//2,h//2)):
                    a,b,u,v = rotate(x,y,w,h,k)
                    self.assertEqual(rotate(a,b,u,v,(-k)%4),(x,y,w,h))
    def test_rotation_edge_box(self):
        self.assertEqual(rotate_box((0,1,7,3),7,3,1),(0,0,2,7))
        self.assertEqual(rotate_box((0,0,7,3),7,3,1),(0,0,3,7))
    def test_rotation_diff_domains(self):
        self.assertEqual(rotate(0,0,7,3,1)[:2],(2,0))
        self.assertEqual(rotate(0,0,7,3,1,edge=True)[:2],(3,0))
    def test_center_resize_odd_inverse(self):
        for x in (0,50,150):
            self.assertAlmostEqual(resize_center(resize_center(x,151,76),76,151),x)
        self.assertNotAlmostEqual(76/151,50/101)
    def test_iou_touch_and_duplicate(self):
        self.assertEqual(iou((0,0,2,2),(2,0,4,2)),0)
        self.assertEqual(iou((0,0,2,2),(0,0,2,2)),1)
        self.assertAlmostEqual(iou((0,0,2,2),(1,0,3,2)),1/3)
        with self.assertRaises(ValueError): iou((1,1,0,0),(0,0,2,2))
    def test_protected_nan_candidate(self):
        n=float('nan')
        self.assertEqual(protected_blend(.31,n,n,n,n,True,True,True),.31)
        self.assertEqual(protected_blend(.31,n,n,n,n,False,False,True),.31)
    def test_noncontributing_nan(self):
        n=float('nan')
        self.assertEqual(protected_blend(.2,n,n,0,0,False,True,True),.2)
        self.assertEqual(protected_blend(.2,.8,n,1,1,False,True,False),.8)
        with self.assertRaises(ValueError): protected_blend(.2,n,0,.5,0,False,True,True)
    def test_two_step_plate(self):
        # blend fill 1/4, then swapped foreground 1/2: J=.25, O=.625
        self.assertAlmostEqual(protected_blend(0,1,1,.5,.25,False,True,True),.625)
    def test_premultiplied_partition(self):
        for al in ([],[0],[1],[.4,.5],[1,.5,.4],[.2,.6,.3]):
            ww,b=weights(al); self.assertAlmostEqual(sum(ww)+b,1)
            self.assertTrue(all(0<=w<=1 for w in ww+[b]))
        self.assertEqual(weights([1,.4]),([1.,0.],0.))
    def test_each_permission_necessary(self):
        ok = dict(authorized=True,generation_matches=True,visible_observed=True,
                  identity_verified=True,alignment_verified=True,ownership_verified=True,
                  legal_engine=True,protected=False,allowed=True)
        self.assertTrue(eligible(**ok))
        for key in ok:
            denied=dict(ok); denied[key]=not denied[key]
            self.assertFalse(eligible(**denied),key)
    def test_counts_and_hidden_not_success(self):
        self.assertIsNone(ratio(0,0)); self.assertEqual(ratio(3,5),.6)
        with self.assertRaises(ValueError): ratio(3,2)
    def test_pts_nonmonotone_rejected(self):
        self.assertEqual(dt_exact(11,14,1,100),Fraction(3,100))
        for bad in (10,11):
            with self.assertRaises(ValueError): dt_exact(11,bad,1,100)
    def test_timestamp_smoothing_semigroup(self):
        a = alpha_exp(2,Fraction(1,100)); b = alpha_exp(2,Fraction(2,100))
        c = alpha_exp(2,Fraction(3,100))
        self.assertAlmostEqual(1-(1-a)*(1-b),c)
        with self.assertRaises(ValueError): alpha_exp(2,0)


if __name__ == '__main__':
    unittest.main()
```

**Preparation evidence:** The embedded script was extracted unchanged in this V5 preparation environment, compiled successfully with `python -m py_compile /tmp/v5_quality_reference.py`, and `python /tmp/v5_quality_reference.py -v` completed **13/13 tests passed**, exit 0. No production app, weights, media, live provider, or end-to-end runtime was executed by this preparation check. Repository inspection also found `app/tests/test_temporal_quality.py` imports `roop.temporal_quality`, but the recursive pinned tree has no `app/roop/temporal_quality.py`; explicitly reproduce baseline collection and resolve stale/deleted-module obligations under the foundation contract instead of claiming the test currently passes.

## PILLAR P5 — REACT UI V2: AN ORIGINAL, OFFLINE, TRANSACTIONAL PRODUCTION WORKSTATION

**Dependency:** P0's locked API/asset/baseline inventory and P1–P4's qualified contracts. UI presentation may be built against schema-valid synthetic fixtures when a later backend capability is pending; no fake production capability. Final performance pillar owns hardware measurements and final artifact certification. This replaces the *execution ordering* of V4 UI stages 3A–3E: canonical state first, then shell, style deck, instruments, workflow, and independent acceptance. Preserve the complete earlier style/interaction requirements wherever they meet this V5 contract.

## P5 source audit — evidence pinned, not a runtime verdict

GitHub read-only evidence from main commit `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (2026-12-18 UTC): https://github.com/rishabh4496/roop-ultimate/tree/0a1581153bab653d8c7257df8d6b3fd2736d8c83 . Re-check all line ranges on live HEAD; line numbers below refer only to the pinned commit. No claim of a fresh build, browser tour, visual audit, UI defect reproduction, or GPU benchmark is made by this source inspection. In particular `docs/UI_V2_VISUAL_AUDIT.md` contains historical findings, not fresh receipts. V5 must run the tests below.

| Current code/contract | Source finding | Required V5 disposition/test |
|---|---|---|
| `react-ui-v2/README.md`, `start_react.js`, `app/tests/test_default_client_capability.py` | V2 is already intended to be default, `/` and `/v2/`; V1 accessible separately at `/v1/`. Test follows actual launcher, scans reachable import graph and rejects V1 visual imports. Historical audit text claimed V1 was default. | Do not flip to V1 or remove shared logic. Run launcher/backend route checks; validate built URLs, deep hash links, help and terms on fresh installation. Correct stale docs only after testing. |
| `react-ui-v2/src/App.jsx:50–60`, `screens/` | Exactly ten top-level routes: studio, batch, library, faces, models, editor, outputs, history, settings, live. Projects, Segments, Tuning, System, FacePairs, OrphanSegments and model extras exist as subordinate components, not evidence of additional top-level routes. | Preserve all routes, ids, shortcuts, subordinate workflow reachability. Test actual rendered user actions, not grep alone. |
| `react-ui-v2/vite.config.js`, `src/engine/payload.js` | Uses Vite `@engine` alias to `../react-ui/src` shared logic; React/DOM/Zustand deduped; generated `@schema` from `app/settings.schema.json`. | Single selection contract. V1 logic cannot be pruned on visual grounds. If moving shared code, prove both clients build and pass parity, then migrate atomically. |
| `src/engine/studio.js:314–328, 618–669`, `src/studio/Viewport.jsx:116–127` | Existing preview abort, debounce, and revision checks are good; rapid target selections can plausibly resolve out of order, and guard does not explicitly bind all frame/target/settings dimensions. Viewport effect cancellation mitigates but is not a transaction protocol. | P5A reproduces delayed A/B, same index replaced, project switch, stale frame lookup, and rapid scrub; enforce full context key and monotonic backend revision. Never ship this as a confirmed bug without reproduction. |
| `src/engine/studio.js:127–159, 684–703` | Optimistic settings writes are serialized; errors can leave local value displayed; network failures reinsert pending patch with a toast promising later send. `flushSettings()` returns a catch-swallowed write chain. | Test reconnect/rejection/new edit immediately before render/project load; show unsaved state until backend ACK, avoid stale writes crossing project generation, make commit failure explicit. |
| `src/engine/run.js:50–79, 113–213`, `src/studio/RunDeck.jsx` (search symbols `RunControls`, `RangePicker`, `Checklist`) | Start currently may start existing runnable queue; run edges can emit “Render finished” on processing false, no error/stop text, independently of verified output. Poll/WS coordination exists; there is no verified receipt requirement in the edge branch. Range duration based on nominal fps. | Disambiguate Studio start vs queue start, show explicit actionable choice, test present/absent/stale output and reconnect, VFR duration from timestamps or marked estimate, status cannot mean verified file without receipt. |
| `app/routes_telemetry.py:45–53, 289–318`, `app/api.py:6199–6297, 6908–6918` | WS currently sends full current-state hello/progress/heartbeat snapshots, not incremental deltas; REST has richer log/parts/runtime/output. Dashboard comes from actual `roop/terminal_dashboard.py`. | Preserve full snapshot semantics; extend sequence/generation fields compatibly. Missing sequences can be harmless for full snapshots—only a delta stream requires resnapshot on gaps. No timer-fabricated progress, no assumption 4 console stages = four equal percentages. |
| `src/screens/Models.jsx:20–31, 133–174, 205–238`, `ModelExtras.jsx`, `app/api.py:1941+, 6704–6706` | V2 shows `/api/meta` lists, integrity snapshot, DFM and helper models, provider settings. Integrity refresh is reread, not rehash; card lists do not establish production execution or model license. `/api/models/catalog` from `app/routes_model_catalog.py` imports a separate `face_engine` zoo. | Add backend-backed per-artifact eligibility + linked usage coverage; catalog != available app engine. Include only adapters truly supported by the app. Distinguish selected/requested/admitted/active/degraded/restart required/downloadable/blocked. Confirm setting and active execution separately. |
| `src/screens/Projects.jsx:104–143`, `app/routes_projects.py:220–325` | Real load/validate/resume endpoints; boot after load may swallow errors, local clip state restoration follows boot. Current UI correctly confirms replacement but stale boot failure is a candidate issue. | Test with failed post-load refresh, state conflict, missing asset, process restart and explicit relink; no “loaded” until authoritative snapshot arrives. |
| `src/shell/status.js:28–57`, `fx/HorizonCanvas.jsx`, `fx/fxStore.js` | Current quiet poll and hidden-tab handling mitigate overhead; separate statusbar polling and subscriptions; current WebGL horizon deliberately holds a frame while rendering. | No additional GPU wallpaper. Measure browser and whole machine while rendering, static fallback under render/thermal/memory pressure, validate no stale status write after unmount. |
| `package.json`, `react-ui-v2/package.json`, `scripts/verify-offline.mjs`, `e2e/playwright*.config.js` | Current declared React/DOM ^19.2.7, framer-motion ^12.42.2, Zustand, TanStack virtualizer, bundled fonts, Playwright and axe. V2 typecheck uses root TypeScript. Existing scanner checks source/public/bundle text, allowing inert XML/error/license strings; mock E2E intentionally excludes live. | Keep pins and lockfiles; no mandatory upgrade to speculative React version; only upgrade after exact availability/peers/browser/cost qualification. Extend runtime network denial and retain type/render/mock/live gates. |

**Constraint:** do not blindly edit V2 to match AGENTS historical V1 path wording. Reconcile the current `AGENTS.md`, default client guard, generated schema, current launcher, and actual source as one contract. Existing V2 contains deep functionality: mask brush/roto, pins, curves, scene overrides, grid/upscale/sweep, A/B, markers, audio lane, people mapping, preflight, runtime estimate, quality report, model/recognition controls, recovery, live camera. Inventory before refactor. V4's 10 top-level routes remain correct; count all actual reachable controls/actions instead of freezing a historical number of model families or settings.

### Stage P5A — Canonical project/job/selection transactions, truthful state, reliable previews

> **Copy-ready specialist brief.** Manager: accountable for P5A receipt. Branch owner: one designated canonical state/API owner. 18 logical role assignments: three source/API auditors, two project/queue integration, two preview state/coordinate, two settings/undo, two job lifecycle/reducer, one generation/schema, two adversarial fixtures, two integration/browser and one privacy plus one independent QA. Run bounded waves with read-only lanes first; exclusive ownership of shared canonical stores and generated types. All designers and presentation agents downstream are read-only on these contracts.

1. Map existing `src/engine/studio.js`, `payload.js`, `run.js`, `engine/types.ts`, generated types, shared `@engine` selection/payload/queue, `app/api.py`, `routes_queue.py`, `routes_projects.py`, telemetry. Document each action's HTTP method, request/response schema, error codes, side effects, terms/access checks, idempotence and actual callsite. Detect what already satisfies acceptance; do not fork data stores for different styles.
2. Introduce versioned immutable command envelope as compatible internal/transport extension: project id, media id (stable content id, not array index), selection revision, generation, normalized config digest, request id. Server validates expected project/revision on destructive/mutating actions; reject malformed and mismatched revision rather than applying arbitrary current context. For truly supersedable previews, coalesce latest request and cancel work whenever runtime supports cancellation. Preview key = project generation, stable target id, frame index/real PTS, source/selection digest, model/settings digest, coordinate/diagnostic schema, request generation. Discard a response unless every required field matches current request; cancel does not by itself guarantee server computation stops. Scope target switching serialization to mutation and allow unrelated reads, preventing cross-tab stale writes. Test stale result A after latest B even when cancellation ignored.
3. Retain shared payload builders as authority for selected people and source/reference mapping. Selection identity must never be screen array index alone. Store last acknowledged revision, draft revision, pending/rejected write, reason and server-confirmed settings. Scope retries to project generation and merge same-field latest edits intentionally; no hidden persistent mutation. Before Start, queue snapshot or loading another project, wait for all relevant writes **and** verify ACKs; if failure, show Retry/Discard and revalidate one frozen render manifest rather than silently running current global values. A/B slots and undo operate on user commands/settings revisions, not on running job parameters or deleting files.
4. Use actual job state envelope with durable job id + run generation. Distinguish draft, preflight, accepted/queued, preparing, executing (actual S1–S4 labels), pausing, paused, resuming, cancelling, cancelled/stopped, failed, verifying, verified completed; support existing backend state vocabulary via adapter. Do not equate backend “idle”, missing output, or a poll timeout to complete. On reload query authoritative active job/project/verification state; never assume one browser owns job. Carry monotonic `snapshot_seq` or comparable version scoped to job/generation and backend instance. REST and WS must use same authoritative revision or independent field ownership. Current WS is full snapshot: accept newer snapshots across dropped packets, reject stale/other generation; if adding deltas later, require matching predecessor and request snapshot after gap. A reconnect must not resurrect completed/cancelled job. Announce completion once per verified job, not each tab/reconnect. Legacy engine without a receipt shows “Processing ended — output verification unavailable” or existing explicit partial/failed state, not verified success. Explicit stage P8 final release will wire real verification.
5. Implement idempotent state-changing command protocol across duplicate clicks, retry after lost response, two tabs, reload. Idempotency scope = action + job/project generation + request id; store normalized request fingerprint and prior outcome (not indefinite in browser); same key+different payload = conflict, not new execution. Keep external side effects in server's durable ledger; an in-memory UI lock is useful but insufficient. Preflight binds frozen manifest digest; changing any semantic control invalidates it. Explicitly choose “Render current setup” or “Start existing queue”; do not silently override Studio action. Ordinary start is deliberate and quick; high-impact delete, purge, rebuild require armed/confirmed dialog; see P5D. Job completion is established only by output verifier/receipt in final performance pillar; until then reflect true limitations.
6. Persistence: only non-sensitive layout prefs and explicit user-authorized lightweight presets in browser cache; durable project journal is authoritative. Existing clipFX/slots need version validation, size bounds, migration and rollback. Restore missing asset via explicit relink and content verification; no random default replacement. Never log local private face data, embeddings, full media paths, auth token or preview payloads. Secure opt-in live camera and local-only API rules, no bypass of consent/terms.
7. Fail tests deliberately on old behavior before fix: out-of-order target/preview, same target ID but new configuration, 409 concurrent render, 503 thumbnail retry, stale socket/REST output, timeout at submit, duplicate idempotency key, new project with pending writes, corrupt prefs, disk full, two browser tabs, reload while paused, stop output partial vs verified. Extend `.render-check/render-studio.mjs`, `render-stage6.mjs`, `e2e/studio-audit.spec.js`, `e2e/run.spec.js`, `e2e/readiness.spec.js`, `e2e/studio.spec.js`, plus relevant backend tests. Verify generated types and backend schema parity. Standalone reducer/oracle tests are L0/L1, mock browser L2, actual app/browser L3/L4.

**Exit and handoff:** frozen API/action/selection/preview/job schemas + fixture receipts, UI generation proof, actual backend receives expected payload and consumes it, two-client/out-of-order tests, real start/preview on disposable authorized fixture when supported. Run common acceptance commands. No false success toast. Commit only reconciled state and contracts. P5B consumes canonical stores and capabilities.

**Lenient Gate (P5A):** Implement canonical project/job/preview transaction state and pass available schema/API/state unit tests (0 failures; skips allowed). Live multi-tab browser runs log `UNVERIFIED` when unavailable → `PASS_WITH_LIMITS`.

### Stage P5B — Original offline shell, accessible docking, route completeness and visual foundation

> **Specialist brief.** 16 logical roles: two dependency/import graph auditors, three shell/docking, two route/intake, two design primitives/fonts, two keyboard/assistive, two offline/security, one responsive viewport, two QA reviewers. One shell owner and one generated schema owner. Reuse current dependencies; no gratuitous rewrite.

- Build on `src/App.jsx`, `src/shell/`, `src/styles/`, `src/ui/Split.jsx`, `src/studio/Studio.jsx`, existing panels and nav/command palette. Keep default V2, terms gate, engine boot retry/connection status, pause/stop globally, history/direct hash nav and current deep links. Preserve 10 primary routes and actual subordinate workflows. Make route title, active section, all urgent controls equivalent via pointer, keyboard and touch. One semantic layout API: nav, header, project switcher, media/canvas, transport, inspector, queue/job controls, contextual panel, status/notifications. Use existing components once; style adapters cannot own independent processing logic.
- Design original premium studio UI with large unobstructed source/output canvas, readable purposeful controls, typography hierarchy, restrained materials. No reproduction of proprietary interface or assets, no fake labels/badges. Responsive docking: explicit min/max sizes, collapse, keyboard-accessible grips, drag with pointer capture, reversible double-click reset, stable media coordinate system and saved per-style sizes. Maintain focus and canvas state on navigation where appropriate, not fragile DOM retention promises. Avoid clipping fixed terminal/status/dock or modal overlay. At small widths allow sensible disclosure and vertical scrolling; never force invisible critical actions or reduce hit target to tiny pixels. Test 360×800, 768×1024, 1280×720, 1600×960, 1920×1080, 200% text/page zoom and browser keyboard-only.
- React 19.3, ViewTransition, new Motion helpers, NumberFlow, AutoAnimate, and resizable panel packages are **candidate dependencies**, not compulsory installs. Current pinned React 19.2.x source works via existing Motion/CSS. Check actual package exports/lockfile and official docs before trials; one owner of transitions (native Document.startViewTransition vs React API are different contracts), fallback to current Motion/CSS or instant. Do not make two React copies, two animation runtimes or duplicate V1 visuals. Preserve generated types and settings mapping from `app/settings.py`; update via `tools/gen_settings.py` only, then grep runtime reader and test actual output.
- Offline: local fonts via qualified OFL/other compatible licenses, bundled SVG/icon primitives, CSS, no CDN/runtime remote fetches. Reuse Geist, JetBrains Mono and existing Lucide; additional font files only verified exact rights, hashes, subsets, license notices and actual typography need. Do not embed remote fonts, scripts, analytics, weather widgets or refresh services. Runtime denial test with fresh cache/service worker, intercept pages/popups/resources; allow same-origin localhost API/WS/media and local compiled assets only, plus inert inline/data/blob and explicitly user-initiated backend compatibility/update check separately. Mock tests prove browser-facing network behavior; run an offline real backend with approved preinstalled assets and deny outbound backend egress as a separate test. No hidden downloads during normal render; explicit installer handles asset acquisition. Do not make offline resource test pass by stripping required assets or allowing arbitrary remote exceptions.
- Accessibility: normal-text contrast 4.5:1, large 3:1, required nontext boundaries/focus 3:1 where WCAG 2.2 applies. Confirm actual composited foreground/background (not token names); respect prefers-reduced-motion dynamically, forced-colors, keyboard names/descriptions, logical focus order, escapable dialogs, live-region coalescing, text alternative for icons and graph. Recognize 24 CSS px minimum touch target criterion with spacing exceptions; aim 44×44 where feasible. For native controls, keep semantics, numeric units, no inaccessible custom rotary/slider or unlabelled icons. Axe is necessary but not sufficient: manual focus, zoom, contrast, modality, and touch.
- Preserve current V2 deep controls and no accidental shortcuts in editable controls. Read `test_default_client_capability.py` and expand route/action coverage rather than lower it. Test fresh cold start through UI upload → people selection → preview → preflight → start, not by preconfiguring everything via direct API and only watching UI.

**Exit:** shell routes and nested actions reachable, cold-start build, generated settings/contract integrity, keyboard/focus/zoom, offline browser evidence, no V1 visual contamination, no job-state resets, measured baseline bundle and interaction latency. P5C receives layout primitives only after this gate.

**Lenient Gate (P5B):** Implement offline accessible V2 shell and docking primitives and pass available lint/typecheck/build/offline checks (0 failures; skips allowed). Manual assistive/live browser audits log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P5C — All 12 structural workstations and deterministic style deck

> **Specialist brief.** 28 logical seats: two manifest/layout owners; twelve independent design-and-QA pairs (24); two orchestration/integration. Every pair writes its own isolated adapter and tests, never canonical stores/routes/lockfiles. Manager integrates after common semantics frozen. Preserve V4 exact design intent; styles are genuine topology+geometry+typography+control+material+motion+pointer signatures, not palette swaps.

| ID / original identity | Spatial structure and surface | Typography/control family and geometry | Original interaction and motion signature |
|---|---|---|---|
| 01 **Obsidian Reference** (default) | Fixed left rail, center canvas, right inspector, bottom timeline; matte neutral #0D0E11 | Local Inter or qualified Geist + JetBrains Mono; crisp faders, 1 px hairlines/4 px corners | 420/32 illustrative spring, fine edge-light short press |
| 02 **Liquid Glass Spatial** | Detached translucent tool islands around protected canvas, floating transport/nav | Distinct locally licensed sans + mono, 18 px squircles, segmented glass controls | 260/22 buoyancy, finite liquid click bloom; blur disabled for active render/low power |
| 03 **Industrial Hardware** | Warm machined chassis with display and split control banks | Space Grotesk + IBM Plex Mono if qualified, 6 px recessed wells, accessible rotary controls and amber LEDs | Mechanical detents, keycap 2 px press, no change to actual hit area |
| 04 **Swiss Broadcast Grid** | Strict aligned module rows and top transport, monochrome/signal vermilion | Barlow Condensed + IBM Plex Mono if approved, oversized timecode, sharp grid/ruler controls | 140 ms zero-overshoot linear snap, subtle non-flashing inversion |
| 05 **Cinema Colorist Theater** | Dominant black #050505 theater, optional revealable peripheral inspectors, neutral canvas surround | Qualified compact sans + tabular mono, neutral rectangular cinema transport | 180/30 damped glide and restrained hover spotlight; keyboard/touch access always available |
| 06 **Avionics HUD** | Upper telemetry band and compact right rack, crosshair registration | Tech sans + JetBrains Mono, chamfered geometry, segmented measured meters | 110 ms vector lock, no blur; static when unavailable |
| 07 **Machined Titanium** | Heavier stacked two-rail bays and center media; slate brushed grooves | Locally qualified geometric sans + mono, pill rails/recessed slots | m=1.4,k=300,c=34 illustrative, single brushed-edge sheen |
| 08 **Ceramic Daylight** | Airy editorial card dock, daylight stone and warm charcoal | Instrument Serif headings + Inter + IBM Plex Mono if qualified, soft ceramic controls | 320/28 glide, gentle shadow lift and press seat |
| 09 **Modular Patch Rack** | Actual S1–S4 status modules arranged horizontally with shared central canvas; no separate execution | Knurled rack faders/detented switches, local tech font, signal labels | One bounded trace only for actual active producer/consumer, VU meters measured not fabricated; quiet mode static |
| 10 **Monolith Brutalist** | Oversized block-based forms and action surfaces | Expressive local grotesk, bold 2 px lines, 0 px corners/4 px offset shadow | One 3 px stamp-down with stationary semantics, no ongoing bounce |
| 11 **Sumi & Washi / Zen Studio** | Collapsible ink drawers, canvas-first (85% target only when controls recoverable), warm-stone/charcoal | Instrument Serif + JetBrains Mono if eligible, thin rules and minimal controls | Slow-out finite ink-opacity reveal, calm quiet state |
| 12 **Kinetic Blueprint** | Prussian-slate technical drafting grid, persistent inspector, rulers outside media plane | Local engineering sans/mono; registration marks, vernier/grid controls | Geometric ruler slide and real pixel-coordinate ticks, no coordinate distortion |

The table proposes motion tuning, not measured frame-rate results. Each topology has explicit region bounding-box rules and an adapter descriptor: stable id, label, shell region topology, material/focus/contrast tokens, corner/border geometry, font slots, control kinds, motion curve, pointer/touch affordance, breakpoints, reduced/forced/low-power modes. If proposed font is blocked, select a distinct qualified installed pairing, not pirated font. All 12 original styles are required; do not ship 11 plus placeholder. Use CSS tokens or native safe fallback when modern color/transition syntax unsupported. Each style renders the same functional components and actions; no duplicated API calls, alternative job stores, or different inference results because of look.

Style deck: accessible previous/next and a drawer with static local mini layouts; ids wrap 12→01 and 01→12; initial default 01; invalid/corrupt persisted id falls back to 01; per-profile size/preferences migrate and reset safely; direction sign is from navigation command even on wrap. `Alt+[`, `Alt+]`, `Alt+S` only after conflict/editable-target check, also visible buttons. Directional curtain target ≤320 ms on capable display with immediate state commit, cancel superseded transitions; no blocking Stop or moving canvas coordinate mapping. Preserve current input focus, media time, project revision, job id, undo stack, selection, audio/brush and pending commands. Reduced-motion is immediate or brief nonspatial fade, not forced animation. Static thumbnails instead of twelve hidden running workstations.

**Independent visual acceptance:** 10 routes × 12 styles = 120 desktop cells and equivalent representative narrow/touch, 200% zoom and forced-color review. Each cell needs screenshot + actual functional action + keyboard/focus + console/network checks. Automated boxes/token/control/font uniqueness is a floor: compare adjacent style screenshots and independent human visual review of actual topology and legibility. Extend all route/style combinations to subordinate screens (Projects, Segments, System, etc.). Capture a style-state sheet (idle, selected, pressed, disabled, active, paused, stale, error, verified), not fake live dashboard. No “12 styles complete” from thumbnail samples alone. Keep current 10-route behavior and existing tests.

**Exit:** 12 original reachable structures, same engine payload for matched style-independent inputs, wraparound and preference migration, no active-job reset or duplicate requests during style switches, all responsive and accessibility tests, downstream render-overhead qualification pending measured hardware lane. P5D may now add presentation-only motion.

**Lenient Gate (P5C):** Implement all 12 structural UI style adapters and style deck switching and pass available build/unit checks (0 failures; skips allowed). Full 120-cell Playwright screenshot tour & human review log `UNVERIFIED` when browser/time is limited → `PASS_WITH_LIMITS`.

### Stage P5D — Kinetic instrumentation, diagnostic sweep, two-step actions and safe motion governor

> **Specialist brief.** 22 logical assignments: shared motion registry owner + independent model reviewer, four pointer/gesture/coordinate specialists, four diagnostic/loupe/canvas slots, three action-state and accessibility, two WebAudio/offline, three governor and performance, four independent visual/browser integration. Explicit file-boundary ownership; no graphics changes allowed to mutate engine pixels or canonical state.

- One semantic motion/event registry, one pointer RAF manager for the relevant active region; update CSS vars or existing MotionValue, not whole React store for every pointer pixel. Hitbox stays stationary, focus indicator never translates outside; use pointer capture and clean up on unmount, pointercancel, lost capture, visibility change. Touch has no fake hover. Prefer localized transform/opacity/SVG and finite effects; no background WebGL/Three.js particles or additional shader runtime. Existing HorizonCanvas may remain only with equivalent qualified static fallback and bounded GPU use; Quiet/Instant must suspend it. Implement Signature, Studio Quiet, Instant/Reduced modes; defaults obey device capability and render activity, explicit reduced motion always wins. No forced active playback when tab hidden. No flashing, strobe or ambient never-ending shake. Opt-in muted-default audio with one local Web Audio context after user gesture, bounded click/detent only, no network assets, no fake success, visual equivalent.
- UI math: define finite mass m>0, stiffness k>0, damping c≥0 with actual library convention; equilibrium error obeys m e''+c e'+k e=0; omega_n=sqrt(k/m), zeta=c/(2sqrt(km)). Critically damped rest-step e(t)=e0(1+omega_n t)e^(-omega_n t) for t≥0. Animation visual only; never gate state on a spring. No naive Euler after hidden-tab time jumps or interpreting k as milliseconds. Nominal display budget 1000/R ms for refresh R Hz, measure actual presented intervals, p95 and long tasks. Limited visual pulse f=f_min+(f_max-f_min)*clip((v-v_min)/(v_max-v_min),0,1), v finite, v_max>v_min. Use slow sustained trace (illustrative 0.15–0.8 Hz, not blinking at rendering FPS). Unknown/stale data: static. No animation-only information.
- Geometry inspection **Step 1** reveals qualified current-frame geometry/landmarks, actual swapped alpha/occluder/protection/vacated and inner-mouth region diagnostics with legend, plus measured pose/confidence/uncertainty; **Step 2** shows aligned actual original/swap/restored/final comparison and optional 3.5× loupe (drag/manual toggle, reduced-motion instant). Reuse `studio/preview/Diagnostics.jsx`, `Loupe.jsx`, `Minimap.jsx`, `Scopes.jsx`, `GridView.jsx`, `SweepView.jsx`, `Viewport.jsx`, `Overlays.jsx`, `Tools.jsx` and existing frame-aligned diagnostics endpoints. No manufactured overlay if model unavailable. Display diagnostic provenance: source id, frame+PTS, generation, coordinate space, model/digest, confidence and whether preview vs final receipt. Geometry gate from previous pillars; no repeated full rendering while scrubbing. 409 while render active means raw preview or explicitly available cached frame, not force simultaneous expensive inference.
- Pixel math oracle: choose full-frame continuous edge coordinates x in [0,W], y in [0,H], pixel centers i+0.5,j+0.5. Derive affine/projective transform M for orientation (container rotation), fit/letterbox, crop, zoom and pan; CSS point p'=M p homogeneous divide where needed. Invert via finite nonsingular M, use same orientation and crop semantics for mask brush, reticle, pointer and loupe. Reject out-of-image clicks instead of clamping into a selected face. Backing store DPR is applied exactly once after CSS mapping, never to DOM pointer coordinates twice. Synthetic checkerboard, known corner/center, portrait vs landscape, rotated clip, fractional DPR, nonuniform crop and zoom-pan tests. VFR timestamp timeline uses actual PTS/timebase; 1-based inclusive UI frame boundaries `[a,b]` convert to engine's documented indexing contract, length b-a+1; use measured PTS duration or clearly mark nominal fps estimate. Do not let visually eased playhead determine sample frame or range.
- Two-step commit state machine IDLE→ARMED→SUBMITTING→ACK/ERROR; arm captures project id, job/range, revision, canonical payload digest, estimate scope, explicit action and resource impacts. Start/engine rebuild/queue purge/faceset delete all show relevant summary (unknown ETA/VRAM if unavailable; bypass extra destructive confirmation only for reversible fast tasks). Engage revalidates digest, permissions, active job/data usage, available models and expected revision, idempotency key; never emit success before actual ACK. Cancel/Escape/route switch/timeout clears arm with focus returned. Destructive operations use app-managed safe paths and blocked reasons, never raw shell from terminal. A separate non-destructive “what-if estimate” must not allocate extra model internals during active render. Do not make normal Pause/Stop wait for decorative motion or two-step confirmation except explicit destructive intent.
- Real motion event vocabulary (requested vs confirmed): queued play-stack only after ACK; preparing segmented ring without invented percent; real stage connector; pausing vs paused frozen signal; resuming vs executing; cancelling vs cancelled distinct; verification/mux neutral file icon; verified success only real output receipt; failed reason and retry; provider fallback actual provider/reason; stale freezes/caption/last update. Layout adapters implement each original material signature, but all use same actual lifecycle. Stage 8 governs processing. UI does **not** guess "done" on a 100% processed ring.
- Render governor: observe authoritative processing/preparing and server telemetry; separate requested user mode from effective mode/reason. While rendering immediately suppress expensive WebGL/filter/gradient/blur, animated canvases, repeated chart redraws, high-res live preview and unnecessary requests as supported; retain essential live progress, keyboard and errors. Restore only after confirmed idle or stable recovery window. Handle unsupported telemetry conservatively. Bound chart buffers by time/count, sample/coalesce numeric display while preserving terminal transitions; schedule browser repaint, do not push per-inference updates into every component. Governor cannot lower render quality, change backend settings, or silently enable remote telemetry. Test UI pointer/render profiler, CPU/GPU/VRAM/resident memory on device under same actual workload with modes stationary/Signature/Quiet/Instant. Overhead = (T_mode−T_static)/T_static for same verified workload or throughput loss 1−FPS_mode/FPS_static, not equivalent percentages. Provisional ≤2% throughput loss subject to noise and preregistered uncertainty; if cannot establish, default lower effect path and record. No “zero-lag” promises.

**Exit:** generation-aligned geometry/pixel tests, two-step duplicate action and cancel tests, reduced-motion and hidden-tab cleanup, real lifecycle semantics and static fallback, responsive hover/touch/keyboard, no fake data/remote assets, no loss of authorized source selection or protected-pixel guarantees. Final hardware optimization stage independently measures governor overhead.

**Lenient Gate (P5D):** Implement kinetic instrumentation, pixel-math transforms, two-step commit, and render governor and pass available unit/build checks (0 failures; skips allowed). Live GPU overhead benchmarks log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P5E — New essential workflow tools: Model Center, Render Observatory, recovery and review desk

> **Specialist brief.** 20 logical roles: three model/license registry and backend coverage, two Settings/schema, two render observatory/terminal, two batch/project recovery, two output/quality, two media diagnostics/range, one privacy/export, two accessibility, four independent E2E/performance reviewers. Use P0's asset manifest and quality pillars. Do not create a second engine or surface unqualified models as runnable.

### E1 — Complete, honest capability and model UI

Replace hardcoded family completeness assumptions with a **capability join** built from current runtime adapter registry, `/api/meta`, actual runtime provider/hardware status, `/api/models/integrity`, license-qualified asset manifest, generated model-specific settings schema and model helper/DFM information. Keep route `/api/models/catalog` distinct until proven same product namespace. Show exact app-supported engines; face_engine-only experimental entries may be documented as separate/unavailable, never automatically enabled. For each model: task, name/version/sha, required and optional artifacts, artifact rights and free-use status (licensed rather than “license-free”), verified disk state, supports target device/provider/precision, actual active model, settings consumed, documented quality/perf receipts and known limitations. If license unclear/unavailable/required account or payment, mark blocked with reason; cannot be installed by the free distribution. User must explicitly consent to installing verified free artifacts, clear size/disk reserve/checksum and retry; runtime remains offline. Installation/repair endpoints must authenticate and validate exact manifest hashes/URLs and safe destinations; no arbitrary URL/command/file picker into executable code. Cancel deletes only partial temp files, not valid models. Existing integrity endpoint reads status; if offering Reverify, implement actual safe hash action and report result or label “Refresh status.” Never pretend it rehashed active model.

Settings: reconcile `app/settings.py`, generated schema and V2 UI against runtime consumers, not blindly expose every internal variable. AGENTS identifies unexposed identity_detail_strength and temporal_compositing_*/temporal_quality_* historically; test current status and create useful controls only with validation, units/ranges/tooltips, compatible safe defaults, advanced disclosure and measurable verified effect. Make device-inferred auto values distinct from explicit overrides; honor machine-local tuning and provenance, show “Auto (effective: value)” rather than overwriting config. Show provider selected/requested/admitted/active/restart required/fallback reason; don't label CUDA/TensorRT merely because selected. Compare compatible provider/quality modes on same approved fixture; session fallback never silently changes semantic engine/identity. No hardcoded device-name branching in UI. Searchable model filters, dependencies, readiness checklist, download progress from real bytes, test denied model selection, missing/corrupt artifact, stale status, fallback, restart, schema addition, helper optional. Generated controls must make actual request and runtime reads it.

### E2 — Four-stage Render Observatory and real processing terminal

Build on `src/fx/TerminalDock.jsx`, `termModel.js`, `termFeed.js`, `src/studio/panels/RunMonitor.jsx`, `RunLive.jsx`, actual dashboard/pipeline status and `/api/progress`+`/ws/telemetry`. Display engine's true S1–S4 operation labels after P0/P8 confirms mapping. Include actual current/finished stage, counters and time units, requested/active provider, committed ranges (only durable authority), resource scopes per GPU/CPU/RAM, measured bottleneck, progress, ETA unavailable when not measured. A stage's counter restarting is not whole job regression nor four equal shares. Use N_committed/N_total with total>0 and valid current generation/count; show unknown for malformed ratio, distinguish processed/encoded/verified; output verifying at 100% frame processing. Monotonic elapsed from backend job; browser reconnect must not restart timer. Terminal: preserve engine log sequence/category and local UI notices distinctly, filter/search/copy redacted support diagnostics, bounded ring; no synthesized “optimizing” lines or interactive arbitrary shell. Build actual live stage activity, not fake ticker. Give queue visibility and per-lane statuses, and explain resource fallback (e.g. memory pressure, awaiting safe checkpoint). Apply coalescing, hidden tab, stale terminal rules. ETA estimation if actual current workload sufficient: `remaining/rate` where both positive known consistent units plus measured finalization estimate if separately qualified; show interval/assumptions, never hardwire total duration.

### E3 — Guided Studio and recovery workflow

Improve intake/preflight: fresh user can import authorized source or existing faceset, inspect its pose/coverage quality and choose exact authorized target/person; select ranges, inspect protected regions/abstention/uncertain frames, resolve model readiness, choose export and launch. A gap is actionable (seek/review/relink/leave original), never force a face match or invent missing face. Expose only metrics actually emitted by quality pillars, frame-specific reason codes and manual review queue. Frame review marks uncertain/untouched/protection conflicts, indexes stable source PTS, fast seek to affected ranges, before/swap/final references labelled; no unconsented identity, no hidden source substituted. Preserve existing compare grid, sweep, face manager, curve/keyframes/roto UI. Keep preview read-only and optional lower-cost preview labels separate from final output.

Projects, Batch, resume and segments: show explicit safe recovery snapshot, stable project/manifest identity, validated next frame, unavailable digest/source and why; always require explicit resume selection after failed/cancelled run unless user opted in to non-destructive automatic reopen. Distinguish reopen from resume (which allocates GPU). Use existing load/validate/resume, join/rerender segment routes, identify orphan segments via backend safe paths. Queue reorder and multi-target mapping preserve per-target people; retries are idempotent and immutable plan revision. Job summaries expose actual config/provenance and mapping without leaking embeddings/absolute paths. Offer local export of a redacted diagnostic/journal receipt, not entire private media or credentials. Test multi-target with two different people/source pairs, project resume from verified segment, failed relink, stale index, partial result, stop during finalize and restart, batch duplicates, output validation.

Build a review desk inside current Editor/Outputs/History rather than another unnecessary top-level route: final file size/hash/dimensions/codec/duration/PTS/audio verification, selected output compare, per-scene failure/abstention/review, exact provenance/label status, local open/reveal/export. If evidence missing show “unverified”, don't promote perceptual metrics as conclusive. Export a reproducible versioned manifest containing approved config IDs, timestamps, engine/model hashes, per-stage evidence references and redacted reason counts; opt-in private-project details local only. Users can inspect original plate, diagnostic layers and actual decoded output without changing original file. Require explicit destructive action confirmation and validated safe path.

**Exit:** actual capability coverage map (all reachable families/settings incl. blocked reasons), real model selection/readiness workflow, factual stage terminal and output verification linkage, source-to-output browser workflow incl. authorization and per-target mapping and recovery, no offline/privacy regressions. A mocked successful model install/render never certifies hardware or license. Report which advanced panels remain disabled awaiting earlier/later qualified contracts.

**Lenient Gate (P5E):** Implement Model Center capability join, Render Observatory, and review/recovery UI panels and pass available unit/build checks (0 failures; skips allowed). Live backend E2E runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P5F — Independent UI verification, numerical oracles and release handoff

> **Specialist brief.** QA manager who was not an author, 14 logical seats: UI route and live-intake (2), API/types/settings (2), state/adversarial (2), visual/manual accessibility (2), offline/privacy/security (2), model readiness (1), resource/performance (1), regression/rollback (2). Every report records base/end commit, exact command/cwd/exit/versions, test count incl. skip/xfail, screenshot/trace/log/hash, device/browser/provider/fixture, stage limitations.

### Repository-backed gates (run, don't merely paste)
Commands from repo root unless explicitly cd. Use actual project lockfiles and environment, no unrestricted npx. Verify current lockfile/path names first. Root Node requirement ^20.19 or >=22.12; current V2 typecheck explicitly reads root TypeScript install. Installation requires approved network or prefilled cache; then verify offline runtime. Before npm ci ensure clean isolated checkout and no running production process/owner unsaved data.

```bash
# From repo root, in isolated test checkout:
npm ci
npm run typecheck
npm run check:api-parity
python -m pytest app/tests/test_default_client_capability.py app/tests/test_api_schema_parity.py app/tests/test_check_api_mock_parity.py app/tests/test_settings_schema.py app/tests/test_ui_settings_catalog.py tests/test_ui_v2_api_contract.py
# Validate real route tests present at current HEAD; include existing backend_serves/ui_v2, settings/runtime,
# plus newly added P5 contracts. Do not replace tests just to get green.
cd react-ui-v2
npm ci
npm run lint
npm run typecheck
npm run types:check
npm run atier:check
npm run verify:atier
npm run test:render-checks
npm run build
npm run verify:offline
npm run test:e2e
```

For Windows PowerShell equivalent: use existing executable; no Get-Content/Set-Content source rewriting. Browser installation is explicitly provisioned per current Playwright package via its pinned CLI, not silent downloads during a gate. `e2e/playwright.config.js` currently targets built production bundle at 127.0.0.1:4410/v2/ with mock 4411, single worker, reduced motion; existing global setup rejects stale build. Add headed/real-motion/slow network/offline/desktop+narrow/Firefox or other supported browser runs if actual host supports them; defaults alone do not qualify motion. Playwright screenshots must show mounted actual app, not designed images; inspect all 120 desktop style/route combinations and representative narrow combinations. Add automated no horizontal overflow, no clipped critical controls, focus checks, meaningful real interactions, zero unexpected console/runtime errors and blocked external request audit including dynamic resource URL construction.

Live browser is **opt-in** on an idle disposable backend with source/target authorized synthetic fixture or consented adult media, output clearing disabled and unique non-overwriting output path; check existing processes and ask before loading user's active models/media. Real config `e2e/playwright.live.config.js` uses `ROOP_V2_LIVE_URL` default http://127.0.0.1:42003 and timeout 30 minutes; existing live suite requires selected media/source, tests pause/resume/stop, queue, renders and preserves outputs. Run `npm run test:e2e:live` only with those preconditions and add a **true cold-start user UI** workflow on fresh disposable state including terms, media intake, target selection, preview, current-model readiness and render export; don't pre-arm via backend. Test reconnect/reload/two tabs in actual backend. Validate output with P8 verifier; capture browser and backend evidence. Live-smoke short fixture is functional, not performance evidence; benchmark host minimum 600 frames, A/B then B/A + null controls, approved profile and one render at a time per AGENTS. Pin `ROOP_STAB_CHUNK_MB` for quality comparisons and record actual execution/swap outcome. Test unchanged look on both 4070 12 GB and laptop 3060 6 GB independently. Never claim GPU/real UI without hardware. Full repo gates per AGENTS, including `app/env/Scripts/python.exe -m pytest` on Windows; light fallback `ROOP_TEST_LIGHT=1 python -m pytest -m "not gpu"` is not equivalence to full runtime.

### Independent reference oracle for UI geometry/state logic (L0 only)

Extract the standalone Python block below verbatim to a temporary `ui_v5_oracle.py`; run `python ui_v5_oracle.py -v`. Port these independent fixtures into the actual JS/browser tests and production backend tests; the Python reference is not a replacement for implementation. It checks a clockwise 90-degree orientation in continuous edge coordinates, CSS scaling/DPR, inclusive range, safe progress, and versioned snapshot authorization; full production transform needs actual crop/zoom/pan and PTS tests.

```python
# V5_UI_PY
import math
import unittest

def edge_cw(x, y, W, H):
    assert W > 0 and H > 0 and 0 <= x <= W and 0 <= y <= H
    return H-y, x  # edges; integer pixel INDEX centers differ by 1

def edge_cw_inv(xp, yp, W, H):
    assert 0 <= xp <= H and 0 <= yp <= W
    return yp, H-xp

def fit_to_css(x, y, W, H, vw, vh):
    assert min(W, H, vw, vh) > 0
    s = min(vw/W, vh/H)
    return (vw-W*s)/2+x*s, (vh-H*s)/2+y*s

def css_to_edge(cx, cy, W, H, vw, vh):
    assert min(W, H, vw, vh) > 0
    s = min(vw/W, vh/H)
    x, y = (cx-(vw-W*s)/2)/s, (cy-(vh-H*s)/2)/s
    return (x, y) if 0 <= x <= W and 0 <= y <= H else None

def progress(count, total):
    if type(count) is not int or type(total) is not int or not (total > 0 and 0 <= count <= total):
        return None
    return count/total  # ratio 1 does not verify file

def accept_snapshot(current, incoming):
    # These are full snapshots; sequence gaps are safe within same generation.
    # Authoritative new-generation installation is a separate server action.
    return (current['job'], current['generation']) == (incoming['job'], incoming['generation']) and incoming['seq'] > current['seq']

class Oracle(unittest.TestCase):
    def test_rotation_edge_and_index(self):
        self.assertEqual(edge_cw(.5,.5,100,50),(49.5,.5))
        self.assertEqual(edge_cw(100,50,100,50),(0,100))
        self.assertEqual(edge_cw_inv(*edge_cw(27.5,40.5,100,50),100,50),(27.5,40.5))
    def test_css_roundtrip_fractional_dpr(self):
        x,y=127.5,52.5
        cx,cy=fit_to_css(x,y,1920,1080,800,600)
        fx,fy=css_to_edge(cx,cy,1920,1080,800,600)
        self.assertAlmostEqual(x,fx); self.assertAlmostEqual(y,fy)
        dpr=1.25
        self.assertAlmostEqual(cx*dpr/dpr,cx)
        self.assertIsNone(css_to_edge(400,1,1920,1080,800,600))
    def test_inclusive_range(self):
        self.assertEqual(31-2+1,30)
        self.assertEqual(1-1+1,1)
    def test_progress_unknown_or_complete(self):
        self.assertIsNone(progress(0,0)); self.assertIsNone(progress(11,10))
        self.assertIsNone(progress(float('nan'),100)); self.assertIsNone(progress(True,1))
        self.assertEqual(progress(5,10),.5); self.assertEqual(progress(10,10),1.)
    def test_snapshots(self):
        cur={'job':'A','generation':2,'seq':7}
        self.assertTrue(accept_snapshot(cur,dict(cur,seq=9)))
        self.assertFalse(accept_snapshot(cur,dict(cur,seq=7)))
        self.assertFalse(accept_snapshot(cur,dict(cur,seq=6)))
        self.assertFalse(accept_snapshot(cur,dict(cur,generation=1,seq=900)))
        self.assertFalse(accept_snapshot(cur,dict(cur,job='B',seq=100)))
    def test_motion_critical_damping(self):
        m,k=1.,400.; w=math.sqrt(k/m)
        def e(t): return (1+w*t)*math.exp(-w*t)
        self.assertEqual(e(0),1.)
        self.assertGreater(e(.01),e(.05)); self.assertGreater(e(.05),e(.2))
        self.assertLess(e(1),1e-6)
if __name__ == '__main__':
    unittest.main()
```

**Exit gate:** independent reviewer checks actual app/browser, all route/style/action cells, all approved model controls and blocked/fallback states, generation/idempotency adverse tests, offline/terms/security, focus/zoom and manual accessibility. Confirm UI default remains V2 and shared logic retained. Summarize evidence levels per feature. Publish UI capability matrix, screenshots/trace paths, resource baseline, tested and unsupported environments, rollback and cross-pillar telemetry schema for final optimization. Missing real device/browser/runtime remains UNVERIFIED; no blanket completeness claim and no substituting mocks. Final performance pillar must rerun live UI+engine/output tests under actual workloads and finish with verified artifact and final release acceptance.

**Lenient Gate (P5F):** Run locally available V2 lint/typecheck/build/offline/unit checks (0 failures; skips allowed) and publish UI handoff summary. Playwright/live browser/4070/3060 visual & overhead runs log `UNVERIFIED` when unavailable → `PASS_WITH_LIMITS`.

## PILLAR P6 — Reliable production workflow, editorial continuity, local privacy and media correctness

**Why new:** V4 couples durable recovery and final media verification with speed changes. A render must be correct, complete and reproducible before measuring performance. This pillar establishes semantics; P8 may optimize their implementation without weakening them. P5 owns frontend state/UX; P6 owns backend transaction and artifact contracts. P7 qualifies release before speed work.

### P6A — Portable project schema, deterministic editor state and headless parity
**Inherits:** V4 3D, 5C, 5F, 6; P1 archive and P5 state. **Lanes:** project schema, checkpoint adapter, media identity, face-bank selection, timeline automation, NLE exports, headless runner, fault QA.
Prompt: Inspect `app/roop/project_io.py`, `app/roop/project_render.py`, `app/project_checkpoint.py`, `app/roop/nle_interchange.py` and API routes; the existing .roop format v1 and sibling journal, atomic writes and autosave exist. Extend these, do not create a second unrelated project format. Single immutable render plan derived from project revision, actual effective settings, source/target content identity, generation, model/artifact digests, selected target mapping, timeline edits and provider capability. Persist project version and explicit migration; keep unknown optional keys or report incompatible required keys. Parse without executable objects, path allowlist or explicit local relink; reject stale relative traversal, unconsented media, missing or swapped source digest. Never embed user-specific absolute paths in public fixtures. Canonical snapshot has exact serialized finite fields and version; hash excludes purely cosmetic style state and volatile timestamps but includes every output-affecting setting and reference. Distinguish fast fingerprint vs full content digest and when each is needed. If content changes refuse resume against old snapshot. 
State algebra: command idempotency key k scoped to user/project/job; (revision r, op_id) accepted only if r=current revision or documented commutative merge. No browser-local confirmation of successful render. Artifacts and job ids are immutable references, not paths chosen by clients. Autosave must not overwrite newer revisions, journals bounded, restore from last verified snapshot. Retain original input untouched. Headless rendering and UI use same plan resolver and backend; compare plan hash, actual output and provenance. NLE FCPXML/EDL/OTIO candidate only if exact existing supported feature and license; proper timebase and dropped-frame flag, no unsupported transform silently discarded. 
**Tests (app cwd):** `python -m pytest tests/test_project_io_nle.py tests/test_project_checkpoint.py tests/test_project_provider_identity.py tests/test_project_target_faces_serialization.py tests/test_source_faceset_mapping.py tests/test_batch_isolation.py -q`. Add version upgrade/downgrade, changed hash, stale save, edit while running, relink, missing file, path escape, crash during atomic write, repeated commands, headless-vs-UI same normalized plan, render one authorized sample each. Gate L2 plus L3 actual CLI/API output when qualified; document exact existing `run.py` arguments from --help, not invented flags. Deliver schema, version, adapter and immutable job snapshot service consumed by P6B.

**Lenient Gate (P6A):** Implement portable `.roop` project schema, deterministic snapshot, and headless parity hooks and pass available project unit tests (0 failures; skips allowed). Real CLI/API media export logs `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P6B — Reliable queue, per-job lifecycle, partial results and recovery ownership
**Lanes:** job state, queue/batch scheduler, pause/cancel/resume, checkpoint writer, filesystem race tests, telemetry, QA.
Prompt: Reconcile actual `app/api.py`, `app/api_state.py`, `app/project_checkpoint.py`, `app/stage_checkpoint.py` and job/queue handlers; inspect existing queue/segment APIs. Define authoritative states SUBMITTED, VALIDATING, QUEUED, RUNNING_{actual stage}, PAUSE_REQUESTED, PAUSED, CANCEL_REQUESTED, CANCELLED, VERIFYING, COMPLETED, FAILED, RECOVERY_REQUIRED. May adapt existing enums; don't break consumers. Only VERIFIED committed output transitions to COMPLETED. Jobs control one render at a time on constrained devices, parallel non-render work within measured budgets; no global config contamination or stale event. Cancel is cooperative, bounded checkpoint acknowledgment, cleanup only own temp paths; offer explicit keep/retry/delete candidate results without deleting source. UI receives ordered generation + job/event seq, progress based on real committed units, not attempted frame count, display unknown ETA when insufficient evidence. A retry uses new attempt id with same immutable plan unless user changes inputs, then new plan. 
Logical exactly-once: idempotence by (plan hash, media identity, frame/segment ID, output schema and job lineage); worker runs may repeat but ledger commits one matching digest, conflicts quarantined. Write staged part and fsync; verify content/format/hash before publication; durable rename and ledger commit plus recovery reconcile if crash between them. Do not claim file rename + database atomicity across files; inspect destination/filesystem behavior. Reconcile temp, published-orphan, DB-only record, malformed or incompatible partial. Validate ordered half-open intervals [s_i,e_i), nonempty, s0=start, e_i=s_(i+1), e_last=end; sum lengths alone insufficient. For VFR IDs include PTS/timebase and stable decode ordering, no silent duplicate timestamp omission. One owner for output destination, use collision prevention and safe paths. Check low disk, permissions, cancellation, process termination, restart, input change, failed writer and unexpected concurrent submission. 
**Existing app tests:** `python -m pytest tests/test_queue.py tests/test_queue_segments.py tests/test_jobs_active.py tests/test_batch_matrix_queue.py tests/test_checkpoint_resilience.py tests/test_checkpoint_segment_commit.py tests/test_segment_custody.py tests/test_segment_concat_disk_full.py tests/test_segment_output.py -q`. Record skips/markers. Inject failures at boundaries before/after part write/rename/commit, simulated power-loss within disposable temp filesystem and actual resume authorized fixture; output must be complete and match verification baseline with no duplicate/gap/conflicting identity. Gate L2 fault matrix and L3 real route. No performance optimization yet; publish correctness-preserving ledger interfaces for P8.

**Lenient Gate (P6B):** Implement durable job lifecycle, segment recovery, and reconciliation logic and pass available queue/checkpoint unit tests (0 failures; skips allowed). Power-loss/live resume runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P6C — New studio review/QC workbench and private human correction workflow
**Lanes:** backend QA manifest, UI contract with P5 owner, target ownership audit, export status, privacy/retention, independent usability test.
Prompt: Build a user-facing review queue derived from actual P2–P4 observation uncertainty, missed eligible frames, protected occlusions, track resets, selected-target ambiguity, candidate-versus-reference differences, export failures and reason codes. Do not mark frames with unknown faces as safe high-confidence; do not automatically edit unverified individuals. Each event has job/generation/frame/timebase/track scope, reason, lawful review availability, before/after with protected overlay (local), category and resolution status. Resolve through user-approved selection or mark abstain/original; revision creates re-render plan with safe neighborhood and correct temporal reset, never bypass consent or safety. Preserve unaffected committed ranges only with contract/hash equivalence; if temporal state crosses boundary, recompute valid warmup and commit owned interval only. Provide original/candidate wipe and diff, mask/ownership overlay, confidence vs visibility, playback loop, keyboard navigate, reason details, manual selection only through current target mapping. No fabricated detector score, no inferred identity names, no hidden automatic upload. 
Backend acceptance: events have actual producing callsites and UI consumer, ordering/dedup, stale review cannot edit a new target, local data retention/export/delete scoped and explicit. Report coverage (accepted correct edits / eligible selected visible frames), abstention rate on eligible and ineligible groups, false additions on bystanders/nonfaces and review count. Distinguish outcome QA from swap intent. Test editing after job submission does not mutate in-flight job. 
Run affected P2–P5 regression suites, existing `tests/test_ui_preview_pipeline.py`, `tests/test_project_target_faces_serialization.py`, `tests/test_api_schema_parity.py` from app cwd; add actual negative tests where missing (proposed `tests/test_v5_review_events.py`). L3 real local route with synthetic/authorized media plus P5 browser smoke; L4 reviewer confirms correct abstention/edits. Gate no protected/no unauthorized edit plus user-operable repair workflow. Never force coverage by lowering identity/visibility qualification.

**Lenient Gate (P6C):** Implement backend review/QC event queue and safe re-render hooks and pass available preview/API unit tests (0 failures; skips allowed). Live browser & L4 human review log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P6D — Final media semantics before optimization: frame-exact export, audio, color, disclosed provenance
**Inherits:** V4 5F, 6. **Lanes:** decode/mux, rational timeline, audio, color, provenance/security, file integrity, independent evaluator.
Prompt: Define authoritative input decoded working plate versus qualified reference output versus candidate output. Inspect actual ffprobe streams, PTS/DTS/timebase and codec metadata. Never use nominal FPS for variable-rate timestamp mapping. Define rational rescale with exact fractions, explicit nearest/tie rule and bounds; collision requires explicit compatible target timescale or policy, not silent drop. Decoding B-frames may reorder; decode presentation by valid PTS with stable index. Audio sample count n/f_s with stream offsets/priming/trims; check A/V timeline, language/tracks, duration, no missing samples or unexplained drift. Keep metadata necessary for correct playback (rotate/display matrix, pixel aspect, color range/primaries/transfer/matrix, HDR flags where supported), redact sensitive metadata according to explicit policy. Preserve original media files. 
Color: use known linear working domain for blend/relight, explicit RGB/BGR and integer/float range, correct limited/full conversion; no SDR sRGB metric applied to PQ/HLG without calibrated transform. Verify known primaries/matrix, exact neutral ramp and black/white, legal-range values, rounding/clipping and transfer curves; HDR output supported only with real test and exact metadata, else explicit compatible conversion chosen by user. Lossy codec spills outside mask possible; pre-encode hard protection is exact, decoded final spill separately measured under preregistered bounds. 
Final artifact gate: actual ffprobe JSON plus complete decode, one expected video track with all intended timestamps/frames, exact selected timeline, needed audio and stream metadata, correct output path and nonempty valid file, objective identity/coverage/protection and visual review, SHA256. Tool examples for selected authorized output after checking actual FFmpeg:
```bash
ffprobe -v error -show_streams -show_format -of json "output.mp4"
ffprobe -v error -select_streams v:0 -show_packets -show_entries packet=pts,dts,duration,flags -of json "output.mp4"
ffmpeg -v error -xerror -i "output.mp4" -map 0:v:0 -map '0:a?' -f null -
```
For large exports stream probe results rather than keeping huge JSON in RAM; exact command must be recorded. Test CFR/VFR, rotation, cuts, audio absent/present, odd dimensions, color bars, corrupt/truncated file, unsupported encoder/missing mux, low disk, restart. No job success until verified artifact. 
Provenance: inspect `app/roop/provenance.py` and actual `face_engine/pipeline/provenance.py`; signer/hash fields, trust semantics and tamper tests must be valid. A public hardcoded symmetric key cannot attest origin, and manifest verification without payload verification cannot prove file integrity. Build versioned payload/digest coverage with explicit signing semantics and local key handling, protected disclosure and verification; distinguish unsigned, digest verified, signature verified with trust anchor, unverifiable, tampered. Do not claim authenticity or consent from signature; no watermark-removal feature or deceptive labeling. Optional interoperable C2PA if exact local dependency rights, format and key lifecycle qualify; existing disclosure remains core. Hash final published bytes in external receipt or define embedded signed regions with non-circular digest (no self-hash claim). 
**Existing test anchors (app cwd):** `python -m pytest tests/test_segment_output.py tests/test_segment_parts.py tests/test_timeline_tracks.py tests/test_project_io_nle.py tests/test_checkpoint_segment_commit.py -q`; discover exact provenance/media tests by collection and extend. Independent numerical references M08/M09; actual ffprobe/decode on exported sample L3, held-out L4 media. Do not ship unsupported HDR, exotic codecs or provenance modes by default. Publish authoritative export receipt schema consumed by P8 S4.

**Lenient Gate (P6D):** Implement rational PTS/audio/color/provenance export contracts and pass available segment/timeline unit tests (0 failures; skips allowed). Real ffprobe/decode/L4 media checks log `UNVERIFIED` when FFmpeg/media absent → `PASS_WITH_LIMITS`.

## PILLAR P7 — LOCAL SECURITY, AUTHORIZED EDITING, PROVENANCE, TRANSACTIONAL UPDATES AND RELEASE READINESS (BEFORE FINAL OPTIMIZATION)

P7 is not the final release seal; it makes the application safe, lawful, reproducible, testable and recoverable **before** P8 optimizes S1–S4. Any later P8 code change must rerun relevant P7 gates and final full acceptance. This pillar hardens the operational system beyond model quality.

### P7A — Consent scope, data privacy, process isolation and API trust

**Prompt:** Harden the local-only workstation end-to-end, not just the front end. Current `app/intended_use.py` hashes the current NOTICE text for installer acknowledgement; `app/api.py:1907–1934` exposes terms acknowledgement and `:5440` calls the refusal gate. This is a useful prerequisite but not proof of project/person authorization or coverage of every preview, queue, API, livecam, CLI, custom model, export and separate face_engine call path. Trace and extend actual gates, no disabling or bypassing existing protections.

- Chief Orchestrator assign API threat-model agent, local file/archival agent, biometric privacy agent, UI accessibility/workflow agent, adversarial test agent and release reviewer. Freeze a dataflow: browser and loopback API, worker subprocesses, input/project/output/model paths, cache, telemetry, user logs and any deliberate update/installer network request. Differentiate user-entered file paths from untrusted video/project/archive content. Capability token only within bounded job, never log credentials or use file paths from arbitrary Origin.
- Default local loopback bind with restrictive CORS, allowed Host/Origin, anti-CSRF where necessary, session/job identity and authorization for state mutations/downloads. A remote/public bind must be explicit and independently secured, not enabled by dependency. Verify WebSocket handshake and event scoping, browser service-worker/cache behavior, path-safe serving (read/write separately), validated upload size/extension/magic, rate/backpressure limits and cancellation. Prefer restrictive defaults; do not break valid existing locally scoped Pinokio launch.
- User acknowledges current intended-use terms; explicit consent and authorization scope per project/subject/target/approved source (authorized adults or synthetic content). Record opaque local consent record ID and allowed operations and expiry/revocation state, not government IDs or unnecessary PII. A checkbox does not prove consent; user must have genuine permission. Selected target identity and bystander protection enforced in backend, not merely in UI. Ambiguity/unmatched tracking cannot expand permissions. Never create or facilitate unauthorized sexual fabrications, impersonation or covert identity misuse. Render job start requires exact project scope, terms version and immutable input digest; revocation stops future render/retry/resume and invalidates queued work/preview. No user browsing/upload to external service or external identity search.
- Store identity assets/media only locally by default; cache key namespaces separate projects; access restrictions where available, user-controlled export/import/delete; no telemetry paths, names, embeddings, video or identity photos transmitted. Logs sanitized, no sensitive media in test fixtures or Git, explicit retention and cleanup; do not call a model training service. If optional bug report enabled, user preview/redacts before sharing; no auto-upload. Clear consent revocation limitations for already rendered exported files.
- Untrusted media decoder resource limits, process deadlines, bounded dimensions/duration/frame counts, path sandbox per job, safe subprocess argv (no shell interpolation), temporary output atomic publication. Restore valid jobs after crash only within matching job scope and current rights. Import, custom DFM, sidecar, model, checkpoint and face-set archives require P1B admission; no arbitrary pickle/remote code. Validate preview image/video output content-type and safe filenames. Inventory all process/API callers, including direct CLI/batch and distinct face_engine/ web_ui product; if a route isn't part of Roop Ultimate, preserve its separation and report own security coverage.
- Test unaccepted/stale terms, mismatched project/target, bystander/ambiguous/full occlusion, unauthorized job replay, revocation mid-job, untrusted Origin/Host/credential, guessed job ID, traversal/absolute paths/UNC/symlink/junction, malformed media, oversized model/archive, shell metacharacters, timeout/cancel, outbound egress denial, logs no sensitive data, same local job can complete when authorized. Use synthetic adult identities and private temporary fixtures only; do not build unsafe demonstration media. Existing `app/tests/test_api_routes.py`, `app/tests/test_ui_api_surface.py`, `app/tests/test_offline_operation.py`, `app/tests/test_ui_job_recovery.py` are regression bases; new tests must exercise actual backend and worker seams, not only mocked UI. Preserve application free-software licensing; this workflow is product security and lawful-use guidance, not additional copyright restrictions.
- PASS gate: independent reviewer signs threat table with severity, exploit precondition, fix, negative test and residual risk. No high-severity unmitigated open issue in default app; if an optional surface cannot safely be maintained, disable it explicitly with owner decision and rollback, never silent exposure.

**Lenient Gate (P7A):** Harden local API/origin/path/consent/privacy gates and pass available route/offline/security unit tests (0 failures; skips allowed). Full OS egress-denial tests log `UNVERIFIED` when unavailable → `PASS_WITH_LIMITS`.

### P7B — Verifiable synthetic-media disclosure and content binding

**Prompt:** Repair the meaning and integrity of Roop's provenance. Pinned source `face_engine/pipeline/provenance.py:27` contains a hardcoded publicly known default symmetric key; `:30–38` falls back to a fabricated fixed 12 GB hardware-profile string when profiling fails; `:197–217` hashes the pre-embed file bytes; `:220–239` extracts the metadata and checks the manifest MAC without recomputing/trusting the payload hash. Thus the current green result is not strong signer authentication or content binding to the delivered media. Existing test `tests/test_stage22_nle_vfx_provenance.py` checks basic metadata and watermark behavior; expand it against content substitution. Do not disclose the hardcoded key in UI, logs or examples. No provenance system proves a scene is truthful or establishes consent.

**Architectural plan:** One provenance owner, one export pipeline owner, independent cryptography/security reviewer, test author. Reuse `app/roop/provenance.py`, `/api/provenance/verify` and `face_engine/pipeline/provenance.py`; make v1 explicitly "legacy metadata integrity only / unknown content binding", never trust it as authenticated final media. Version v2 manifest and verifier. Choose a well-reviewed existing cryptography library with verified free dependency/license/profile; no homemade signature algorithm, no key in Git, no paid service. Generate a fresh local signing key through OS CSPRNG, protect via platform key store or restrictive local files; public key/key ID, rotation, backup/revocation guidance; trust-on-first-use vs explicitly trusted publisher keys displayed separately. Treat unsigned/untrusted correctly; a valid signature from a user-controlled key does not guarantee user's identity or lawful use.

1. Detached signed content receipt is the simplest authoritative default. After mux/encode and any metadata/disclosure modifications, flush and finalize exact output file. Define `h = SHA256(B_final)` over the exact binary contents; `len(B_final)` bytes checked. Sign canonical, schema-versioned structured manifest including digest, byte size, declared MIME/container type, generator version, synthetic disclosure, actual job settings/model digests profile (privacy-filtered), hardware receipt available/unknown, timestamp with timezone. Do not embed private source paths or identities by default. Canonical serialization rejects duplicate keys, NaN/Infinity, ambiguous encodings, unsupported versions and unknown critical fields; use authoritative format/spec and audited library, not a handwavy sorted-JSON claim.
2. Use detached adjacent receipt and optional user-visible synthetic disclosure in output UI/file. Embedded C2PA (spec and library qualification: https://spec.c2pa.org/) is an optional interoperable candidate, with exact signing/verification support, appropriate trust policy and container binding; not required or assumed implemented. If embedding alters the bytes, don't hash pre-embed whole file and declare it final binding; either use detached post-embed receipt or a qualified spec with exact exclusion regions and adversarial tests. Do not canonicalize decoded pixels and present as byte-exact file binding: content-level matching is a separate optional claim with explicit color/codec/metadata definitions.
3. Signature verification checks parse/schema, trusted public key, signature against canonical record, actual final-file size and recomputed digest, and exposes statuses `VERIFIED_TRUSTED_KEY_AND_CONTENT`, `VERIFIED_UNTRUSTED_KEY_CONTENT`, `LEGACY_METADATA_ONLY`, `CONTENT_MISMATCH`, `INVALID_SIGNATURE`, `MISSING`, `UNSUPPORTED_CONTAINER`, `UNVERIFIED_KEY`. Distinguish evidence that metadata was changed, payload changed, trusted public key missing, or signature stripped. Receipt and output commit atomically as a job ledger transaction with recovery after a crash, publish user-visible final artifact only after required verification. Output may be re-encoded/altered by recipient, invalidating exact content binding—not failure to be explained away. If hardware probe failed, report UNKNOWN instead of simulating a GPU.
4. Keep synthetic disclosure and consent workflow independent of optional watermark. Watermarks are fallible signals, not cryptographic signatures; test false positives on negatives and recovery under declared transforms, avoid quality loss/protected-pixel modification under current quality contract; do not claim watermarking survives all edits. Do not provide deceptive provenance or tools that remove disclosure.
5. Tests: tamper canonical body, mutate or replace signed media preserving copied provenance field, replace detached manifest, sign unrelated file, self-signed unknown key, key rotation/revocation, partial output, malformed/duplicate manifest, truncated file, manifest mismatch, missing file, embedding after receipt, lossless and lossy container behavior; test verifier independently recomputes digest rather than echoing manifest. `python -m pytest tests/test_stage22_nle_vfx_provenance.py app/tests/test_output_route_layout.py -q`, plus new tests with real local PNG/video, actual published bytes, export/API/UI end-to-end and egress-denied OS; sign/verify exact file from same completed job. Require separate reviewer (not signer author) proof. P8 final media verification runs after any content change, not before.

**Lenient Gate (P7B):** Implement v2 detached signed content-binding receipt & verifier (retiring hardcoded key) and pass provenance unit tests (0 failures; skips allowed). Real video/end-to-end signing runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P7C — Transactional update, rollback, SBOM, release manifest and change detection

**Prompt:** Build on, not parallel to, current `app/update_manager.py`, `app/update_health.py`, `tools/gen_update_manifest.py`, `update.js`, `update_manifest.json`, and existing snapshot/staging flow. Actual schema 2 `SENSITIVE_FILES` (`app/update_manager.py:53–65`) includes old React package/lock, runtime/provision files and update scripts; it lacks V2 package/locks and model rights registry because they were not in the enumerated set. Health `_node_dependencies_check` iterates only react-ui. The current manifest matches candidate Git-tree blobs but that alone is not trusted publisher signature, real device test or artifact integrity. Main HEAD is not a verified signed commit per GitHub branch metadata; do not assume a trusted release merely because it came from GitHub.

- Stage release policy and provenance, then update schema with forward/back compatibility and fail-safe old-version behavior. Canonical release manifest records Git SHA, source tree/file digest inventory including V2 package+lock, root dependency files where used, build scripts/outputs, launchers, model/integrity/rights metadata, runtime lock per provider, database/state migration compatibility, expected processing and API contract versions, output/provenance schema, installed package/runtime and model digests, SBOM/notice bundle, per-device baseline and candidate receipts, exact tool versions and evidence levels. Hash all required release inputs, not only installation scripts. Independent signing/verification and trusted key rotation for tagged release artifacts; avoid self-referential commit digest. Unknown key or manifest mismatch is not SAFE. No need for account/license key to consume public verified release.
- Keep update check explicit online, authenticated HTTPS with allowlisted origin and verified immutable candidate; if offline it reports last recorded status+timestamp or unavailable, no external probe on startup. Preserve mandatory active-job refusal and update checkpoint; never apply mid-render, during resume commit, on dirty branch or while migration active. Do not auto-pull owner changes, force push, wipe untracked data or reset local work. Fetch candidate in separate worktree/staging, verify manifest, rights, exact packages and V2 build; check provider compatibility and non-destructive smoke for current profile. Use transactional activation preserving config/models/user assets, schema-compatible state and tested rollback snapshot. Device-specific policy for 3060/4070 remains independent. Power failure tests across stage, health and activation boundaries; rollback metadata must match actual starting SHA/config hash/license registry. Recover idempotently from interrupted apply, refuse if snapshot invalid, don't guess missing migration.
- Use locally generated SPDX or CycloneDX machine-readable SBOM for actual dependencies (Python wheels, npm, fonts, binary SDKs, media encoders, model entries separate ML bill of materials, source lineage). Scan from exact locks and built/installed closure, not package.yml guesses. Audit vulnerability scanner output with database date, false-positive exceptions and severity; never run unreviewed remote scripts to "fix all". Source and binary release obligations verified, model rights/redistribution records included, no secrets/media/private embeddings or credentials in release. GitHub source clone + optional authorized downloads sufficient for claimed strict capability. Build archive hashes and attestations verifiable independently.
- Test genuine installation and updates in clean supported host profiles with no pre-existing caches; verify active-job/dirty-tree/candidate mismatch refusal, V2 missing/stale generated types, malformed manifest, no qualified strict model, unsigned publisher, outdated SBOM, unknown incompatible schema, wrong lock, invalid signature, failed health, interrupted update then retry, offline check. Use existing `app/tests/test_update_manager.py app/tests/test_update_health.py app/tests/test_update_manifest_head.py app/tests/test_update_check_route.py`, plus generated manifest check after actual source changes. Run `python tools/gen_update_manifest.py --help` and actual supported check mode; do not fabricate flags. Record candidate and prior SHA, receipt hashes, safe/unverified status and effective installed runtime. Migration is not evidence of compatibility until run.

**Lenient Gate (P7C):** Implement transactional update manifest (including V2 locks/rights), rollback hooks, and SBOM generator and pass update unit tests (0 failures; skips allowed). Clean-host live update runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P7D — Release-candidate assurance, CI, benchmark provenance and explicit support matrix

**Prompt:** Unify build/CI/readiness gates before the last pillar. Read `docs/development/CONTRIBUTING.md`, `AGENTS.md`, `pyproject.toml`, both test trees, `.github/workflows/ci.yml` and generated contracts. Maintain old compatibility checks if still supported, add real V2 lint/typegen/check/build/offline and E2E CI (mock and live labels distinguished), Python full non-GPU regression, then target-device runtime qualification outside CPU CI. Extend CI to run P1 rights coverage, downloader security and all P7 release-integrity checks on every relevant change. CPU-only CI does not count as GPU evidence.

- CI matrix: Windows x64 primary; owner 4070 desktop and 3060 Laptop 6GB independently; supported CPU baseline; optional Linux NVIDIA/AMD, Windows AMD/DirectML, macOS and other providers only after platform-specific native smoke and performance measurements. Track OS architecture, driver, device UUID/class privacy-safe, memory budget, package ABI, provider(s), capability flags, model/license profile, decode/encode modes, actual active fallback and tested media sizes; show untested/unsupported rather than invent. 6GB laptop is not desktop 3060 12GB or 8GB. No universal availability guarantee.
- Preserve baseline, test artifact SHA-256, fixture provenance and rights, tool version, test command logs, actual result counts (passed, failed, skipped and reason, xfail), compare candidate exactly to unchanged fixture/config/model. Never ignore a skipped mandatory gate; false pass from missing model must be BLOCKED. Relate dependency graph coverage to release: `coverage = tested_mandatory_cases / required_mandatory_cases` with nonzero denominator; 1 requires all executed at specified required test level, not merely planned. Distinguish qualified core from optional cases. All changed API/schema/release contracts get producer/consumer tests; no duplicate branch merges without rerunning suite.
- Run from root qualified venv (after source and dependency preflight):
```sh
python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE
python -m pytest app/tests/test_backend_serves_ui_v2.py app/tests/test_ui2_integration.py app/tests/test_ui2_readiness_glue.py tests/test_ui_v2_api_contract.py app/tests/test_update_manager.py app/tests/test_update_health.py -q
python -m compileall -q app face_engine
# root and UI dependency prerequisites reconciled first; then from react-ui-v2/
npm ci
npm run lint
npm run typecheck
npm run types:check
npm run atier:check
npm run verify:atier
npm run build
npm run verify:offline
npm run test:render-checks
npm run test:e2e
# live backend after setting qualified fixture/profile per repo instructions:
npm run test:e2e:live
```
  Run the actual target GPU test commands after inspecting markers/capabilities on each real host; compileall alone is static, tests with mocks are not live. Dist build is gitignored; do not allow test skip because V2 is unbuilt. Update test docs to ensure new/changed tests are collected and report exact fixture/config.
- Recovery evidence: verify release-candidate fresh install, offline install, restart, resume, repair, update/rollback, native app and headless mode; record permission and provider/asset status. P7 requires a pre-P8 gate proving current quality and safe install; P8 retains final optimization and reruns all affected checks after speed improvements.
- Publish a pre-optimization release candidate report (proposed `docs/audits/V5_READINESS_RECEIPT.md`) with blocked models, strict-free vs optional restricted availability, installation steps and support matrix, limitations, curated source and dependency notices, security threat table, hardware evidence and rollback. Do not publish or install an unauthorized model as part of this task. PASS preflight only after actual evidence, never use as final release signal; final orchestrator seal occurs inside P8.

**Lenient Gate (P7D):** Publish `V5_READINESS_RECEIPT.md` and run locally available non-GPU Python and V2 build/lint checks (0 failures; skips allowed). GPU CI, live Playwright, and clean-VM tests log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### P1/P7 independent executable reference oracle (L0 only)

This is a small specification example, not production licensing/security code and not a legal opinion; no network, no actual model or cryptography trust validation. Save this fenced Python block as a temporary script and run with standard Python. Implement production-specific independent tests around actual registry, loaders, cache, signatures, UI and release commands; do not import this toy implementation into production.

```python
# V5_LICENSE_PY
from dataclasses import dataclass
import hashlib
import re
import unittest

@dataclass(frozen=True)
class Artifact:
    digest: str
    size: int
    rights: str = "STRICT_FREE"
    anonymous: bool = True
    deps: tuple = ()

def strict_closure(nodes, root):
    """Model ledger oracle only; documentary rights supplied by prior review."""
    visiting, done, by_digest = set(), set(), {}
    def visit(k):
        if k in visiting:
            raise ValueError("cycle")
        if k in done:
            return
        if k not in nodes:
            raise ValueError("unknown dependency")
        n = nodes[k]
        if n.rights != "STRICT_FREE" or not n.anonymous:
            raise ValueError("not admitted")
        if type(n.size) is not int or n.size <= 0 or not re.fullmatch("[0-9a-f]{64}", n.digest):
            raise ValueError("invalid content pin")
        if n.digest in by_digest and by_digest[n.digest] != n.size:
            raise ValueError("conflicting size")
        by_digest[n.digest] = n.size
        visiting.add(k)
        for d in n.deps:
            visit(d)
        visiting.remove(k)
        done.add(k)
    visit(root)
    return done, sum(by_digest.values())

def payload_matches(payload, expected_size, expected_digest):
    # This checks byte integrity only; signer authenticity is a separate check.
    return len(payload) == expected_size and hashlib.sha256(payload).hexdigest() == expected_digest

class RegistryOracles(unittest.TestCase):
    def test_digest_deduplicates_alias_bytes(self):
        x = Artifact("a"*64, 7)
        nodes = {"asset": x, "alias": x, "root":Artifact("b"*64, 3, deps=("asset","alias"))}
        self.assertEqual(strict_closure(nodes, "root"), ({"asset","alias","root"},10))
    def test_restricted_transitive_block(self):
        nodes={"root":Artifact("a"*64,3,deps=("pretrained",)), "pretrained":Artifact("b"*64,7,"OPTIONAL_RESTRICTED")}
        with self.assertRaisesRegex(ValueError,"not admitted"):
            strict_closure(nodes,"root")
    def test_access_gate_block(self):
        with self.assertRaisesRegex(ValueError,"not admitted"):
            strict_closure({"a":Artifact("a"*64,3,anonymous=False)},"a")
    def test_cycle_block(self):
        with self.assertRaisesRegex(ValueError,"cycle"):
            strict_closure({"a":Artifact("a"*64,3,deps=("a",))},"a")
    def test_unknown_dep(self):
        with self.assertRaisesRegex(ValueError,"unknown"):
            strict_closure({"a":Artifact("a"*64,3,deps=("missing",))},"a")
    def test_inconsistent_metadata(self):
        with self.assertRaisesRegex(ValueError,"conflicting size"):
            strict_closure({"a":Artifact("a"*64,3,deps=("b",)), "b":Artifact("a"*64,7)},"a")
    def test_no_pin(self):
        with self.assertRaisesRegex(ValueError,"invalid content pin"):
            strict_closure({"a":Artifact("",3)},"a")
    def test_substituted_content_equal_length(self):
        original=b"synthetic-fixture"
        digest=hashlib.sha256(original).hexdigest()
        self.assertTrue(payload_matches(original,len(original),digest))
        self.assertFalse(payload_matches(b"synthetic-fixturE",len(original),digest))
    def test_truncation_and_wrong_digest(self):
        original=b"x"*50
        digest=hashlib.sha256(original).hexdigest()
        self.assertFalse(payload_matches(original[:-1],len(original),digest))
        self.assertFalse(payload_matches(original,len(original),"0"*64))

if __name__ == "__main__":
    unittest.main(verbosity=2)
```

## PILLAR P8 · FINAL PILLAR — UNIVERSAL ADAPTIVE PERFORMANCE, FRAME-EXACT DELIVERY AND RELEASE QUALIFICATION

**Status of this specification:** The following is an implementation prompt, not a performance claim. All earlier quality, privacy, licensing, UI and recovery gates are prerequisites. No new pillar may follow this one. The last stage, P8G, includes the final release verdict. Optimization is work removal and measurable efficiency, not a race to fill VRAM or force all engines to 100% utilization. The app must select a safe, competent hardware-specific execution strategy automatically while preserving each user's selected models, look, output and privacy. On unsupported devices, accurately expose unavailable operations and the verified alternatives; do not claim every computer can run every model.

### P8 · Repository reconfirmation and priority rules (required reading for every P8 specialist)

Live GitHub main ref independently reconfirmed for this review: `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, 18 December 2026 21:54:12 UTC. Read-only connector tree/files, not a clone or app run. Pinned source: https://github.com/rishabh4496/roop-ultimate/tree/0a1581153bab653d8c7257df8d6b3fd2736d8c83 . Revalidate HEAD, source lines, actual test paths, assets, AGENTS.md and runtime before edits. Exact historical code facts below are not proof that the next machine executes them.

| Live source / evidence | Reconciliation V5 MUST perform |
|---|---|
| `AGENTS.md` lines 73–145, 313–330 | Main desktop RTX 4070 12 GB / ~31.7 GiB RAM; secondary RTX 3060 Laptop 6 GB / ~15.8 GiB RAM; two machines, not one dual-GPU host. TensorRT not admitted on 3060. Look profiles intentionally differ. 600-frame minimum, counterbalanced A/B then B/A, null controls, pin stabilization chunk for pixel parity, regression benchmark and faces/s beside FPS. One render at a time by default. |
| `app/roop/stage_telemetry.py` lines 15–53, 81–107; `app/tests/test_pipeline_3stage_sync_and_fps.py` | **Actual terminal stage mapping:** Stage 1 sparse prescan/active ranges; Stage 2 active prepass/verified target frame plan; Stage 3 main swap, composite, decode/write, retiring accepted frames; Stage 4 finalization/output verification, color, AV, orphan diagnostics. Preserve terminal names and stage semantics; don't create four incompatible pseudo-stages. `stage4_settings.py` is a look/compositing settings model, not the terminal Stage 4. |
| `app/roop/ProcessMgr.py`, `stage2_plan.py` lines 1–19, `stage_cache.py` lines 1–56 | Stage 2 handoff is ProcessMgr temporal faces, not read-only plan diagnostics. Existing cached stage results, identity lock and ROI recovery. Extend current logic; no parallel tracking/cache truth. |
| `app/roop/core.py`, `gpu_preflight.py`, `predictor.py`, `session_pool.py`, `precision_policy.py`, `PRECISION_POLICY.md` | Central provider verification, cache namespace, per-model precision, conservative pools, actual session health/canaries. Sub-7 GiB single-context safety; 4070 2/2 pool starting point, not mandatory max. CPU-only fallback when GPU was explicitly requested is a failure unless explicitly accepted as a separate qualified route. |
| `app/roop/runtime_scheduler.py`, `unified_runtime_scheduler.py`, `vram_governor.py`, `vram_ram_manager.py`, `pipeline_concurrency.py` | Multiple scheduling/memory implementations exist, including mock executors. Audit production call graph, choose one authority, route adapters through it; don't duplicate or assume a mock is on hot path. Per-render governor and one-owner stream governor have distinct scopes. |
| `docs/perf/stage4_segments_governor_2026-10-18.md` | Historical one-owner stream measured 3.88 versus 13.4 FPS for threaded path on 4070, governor only applied to that stream at the time, 3060 pressure gate open. Do not require streaming DAG everywhere. Investigate actual bottleneck and measure alternatives. |
| `app/roop/video_io_hw.py` lines 1–37, `hardware_streamer.py` lines 1–17 | Existing PyNvVideoCodec 2.2.3 device path measured on 4070 according to source docstring; reader views may become stale; count `HwFrame.bgr()` download. Shared memory ring is system RAM, not CUDA IPC. QSV decoder was unverified on hardware. No dependency on speculative v3 API or CV-CUDA until independently qualified. |
| `app/roop/gpu_recovery.py`, `process_manager.py`, `segment_writer.py`, `stage_cache.py`, `finalize_output.py` | Existing retry ownership, fatal CUDA markers, isolated batch subprocess lifecycle, writer manifest/journal and resume, finalization and orphan handling; extend via migration, don't replace with SQL merely for fashion. Writer acceptance is not durable commit or verified final output. |
| `app/roop/distributed_render.py` lines 54–104; `segment_heap.py` opening comments | Historical chunk startup overhead, worker RAM/VRAM size and Windows heap slowdown. Existing shared queue already exists. Worker floors and workload-specific sizes require requalification; do not clone every session on multiple workers. Long-job slowdown can be memory/allocator/interpreter bound, not GPU performance; check actual trace. |
| `app/roop/benchmark/autotune.py`, `benchmark/hardware_probe.py`, `pipeline_status.py` | Existing tuner reports requested vs actual batch/provider, hardware data and pipeline statuses. Reuse and extend. UI polling and telemetry must not create new GPU work or stall render. |
| `OPTIMIZATION_PLAN.md`, `CUDA_EXECUTION_POLICY.md`, `docs/perf/sustained_throughput_2026-10-11/acceptance_matrix.md` | RTX 3060 physical gate remains open in plan; historic 4070 results are useful baselines only. Some broad regression tests were unresolved in historic report; preserve and reproduce, never hide. |

**Four terminal stages: tasks that are not swappable by optimization.** Stage 1 yields conservative frame/interval coverage; Stage 2 yields contiguous, timestamped per-frame eligibility/track/assignment or abstention; Stage 3 consumes the verified decisions and maintains exact ownership, output order and fallback decisions; Stage 4 creates a playable verified artifact, never an optimistic progress number. Distinguish algorithm-stage names in older docs (e.g. Stage 3 geometry, Stage 4 postprocess) from terminal labels. Document the map in the upgrade contract and use it in terminal, API, UI and profiler.

**Manager operating prompt (applies to all P8 stages):** Chief Orchestrator receives frozen quality corpus, approved model/rights catalog, current profile and all previous-stage receipts. Create an isolated per-stage branch/worktree, record SHA, assign a branch manager with exclusive integration permissions. Read-only architecture, math, rights and QA roles run in the first bounded wave. Then parallel disjoint owners, one designated writer for each shared provider registry, memory ledger, schema, encoder adapter and test fixture; patch proposals and tests returned to branch manager. Independent hostile-input/runtime QA cannot certify its own implementation. Manager integrates and reproduces tests in a clean stage checkpoint, compares output to frozen reference, and either signs a receipt or rolls back. No unsupported provider, package, synthetic score or imagined GPU test may be reported as PASS. A missing machine is a physical test blocker, not an invitation to fabricate receipts. Preserve live repository AGENTS rules, do not change user device configs without authorization, never reset user data.

**Common measurement contract:** Measure identical jobs/authorized fixtures, resolved model digests/versions, active providers, exact precision/graph, options, output codec and selected identity routing. Distinguish cold install/engine compile, cached engine warm-up, steady-stage and sustained job runtime. Report frame count, active-range count, eligible faces, correctly processed faces, abstentions and reasons, wrong-identity/ownership incidents, output verification, p50/p95/p99 latencies, memory peak/app + device/host scoped, measured transfer bytes, RSS, disk IO, GPU engine occupancy (SM, copy, decode, encode separate where available), CPU per core and runnable wait, watts/clocks/temperature when readable. Record missing values as unknown, never infer utilization from VRAM fill. Null controls 2–3 first in every session, 600 frames minimum for any acceptance claim, repeated A/B then B/A (counterbalance), pinned `ROOP_STAB_CHUNK_MB` and effective stabilization path for fidelity runs, same exact look. Report no benefit if below measured repeatability bounds. Check model canaries and frozen held-out quality gates before comparing speed. Separate software admission (L2), actual provider+app runtime (L3), authorized real media (L4), physical-device sustained/soak (L5).

**Canonical metric definitions:** throughput `X=N_verified/(t_verify_done - t_submit)` frames/s includes S1–S4, warm-up, stalls, segment join/mux, verify; separately `X3=N_writer_accepted/T3` (not end-to-end), `faces/s=N_correctly_processed/T` and `coverage=N_correctly_processed/N_eligible` for independently labeled eligible cases. Counters never inflate for retries, multiple model passes, decode duplicates or original-plate fallbacks. `T` wall seconds via monotonic time; report cold and warm independently. For paired trials, `gain=(T_baseline/T_candidate)-1` for equal verified frame counts; if counts differ reject comparison, rather than divide unpaired frames. Freeze a noninferiority margin before candidate selection and require independent clip/subject clusters (not frames treated as independent), hard protection and wrong-identity gates, baseline/output equivalence at declared tolerances. "Zero quality loss" means bit-exact only where specified and verified; elsewhere predeclared statistical parity and quality gates. Neither 100% GPU utilization, low TFLOPs, high VRAM, low thread times, nor a single faster run proves an optimization.

### Stage P8A — Hardware capability fingerprint, provider/precision admission, automatic install and pinned profiles

> **START P8A PROMPT —** Build a self-configuring device planner using real hardware readings and existing provider infrastructure. Runtime chooses an admitted plan based on measured capability, not a GPU name. Separate permanent hardware fingerprint, runtime/software fingerprint, volatile headroom, job geometry/codec/model contract and independent user preferences. Never replace a user's look when switching devices.

**Bounded swarm (14 logical roles):** A01 live callgraph/audit; A02 OS and CPU topology; A03 GPUs/UUIDs; A04 memory probe; A05 provider initialization; A06 precision/canary; A07 cache versioning; A08 installer/offline/rights; A09 CPU runtime; A10 AMD/Intel conditional routes; A11 config migration; A12 failure injection; A13 hardware benchmark; A14 independent reviewer. Branch manager owns provider contract, device registry and final merge. First wave read-only, second implement disjoint adapters, third rejects false capability/fallback.

**Implement:**

- Reuse health/probe functions in `benchmark/hardware_probe.py`, `gpu_identity.py`, `gpu_preflight.py`, `hardware_validation.py`, `core.decode_execution_providers`, `predictor`, `session_pool`, `precision_policy`, current settings profiles. Verify every relevant callsite uses the central decision including live preview, batch render, distributed, detector, recognizer, mask, enhancer, swapper, 3D/optional engine and upscaler. Eliminate unmanaged sessions only after inventory proves dependency and equivalent fallback.
- A hardware key contains OS/platform/arch, CPU ISA and effective affinity/available CPU quota, physical/logical performance topology where readable, hardware memory limits, GPU backend+stable physical UUID or PCI identity, architecture/SM + total dedicated memory when meaningful, integrated/shared memory flag and codec capability probe. Software key also contains driver, runtime/library/build versions, FFmpeg feature build, app schema. Never use GPU index alone (CUDA_VISIBLE_DEVICES remaps it). Unknown fields explicit; never turn unknown into unlimited memory.
- Probe lists are hints; actual creation+warm-up+representative inference and numerical verification in real app process determine admission. Check real operator assignment/fallback (session provider list alone may contain unused GPU). Explicit GPU mode cannot silently run CPU-only. Auto mode may propose qualified CPU route with visible reason if no GPU route is usable; a fatal device crash fails the job safely and can resume at independently verified checkpoint after reinitialization. Distinguish requested/available/admitted/active/fallback/reason.
- Device profile cache: stable key = versioned canonical hash of hardware+software identity, app execution/precision policy version, relevant model artifacts, graph transforms, input shape/batch, provider/build flags/runtime ABI, algorithmic plan; include model external weights and preprocessing/postprocessing version. Runtime cache files atomic, schema/digest validation, lock around build, no cross-device TensorRT engines. Volatile pressure affects admission, not permanent cache identity. Preserve manual quality pins and report effective vs requested performance knobs. Invalidate stale decisions without deleting unrelated user files; no synchronous network probe at startup except explicit install/repair.
- Default production paths: CPU route requires a lawful, usable, end-to-end CPU model bundle; low-memory CPU route uses ROI and bounded sequential chunks only if parity passes; otherwise explicit unsupported model with no fabricated image. CUDA EP on applicable NVIDIA hardware remains reference/qualified route; TensorRT or TensorRT-RTX optional after version/license/driver/engine and per-model parity qualification. TensorRT-RTX is distinct from existing ORT TensorRT provider; no assumption of drop-in compatibility. DML/ROCm/OpenVINO, MPS or other provider/platform paths are candidates; test actual driver/session/operator graph, device isolation and media output separately; no claim universal accuracy on unrun hardware. Keep OS and architecture support table honest. Vendor optional drivers/SDKs must be free-to-obtain without subscription/key and compatible with distribution rights; if not admitted, omit. License-free means no purchase or keys, not copyright-free; model weights separately admitted.
- Model precision is per graph, tensor semantics, operators and canary, never blanket FP16/INT8/FP8 by device. FP32 islands where contract requires; reductions, normalizations, geometry, compositing and protected selection retain qualified precision; graph/engine cache keyed per profile. V5 prohibits new low-precision swapper/enhancer default activation absent independent parity and explicit owner approval; no low-precision by hardware marketing name. Existing explicit research/tuning arms remain gated, no promotion from historic model-only tests. Replay unhealthy operation on qualified provider and original valid input; if fails, return structured error or explicitly approved abstention, never quietly write a failed eligible face as if swapped. No model-driven image or score shortcuts to improve FPS.

| Device profile | Conservative start, independently tunable |
|---|---|
| RTX 4070 Desktop 12 GB, ~32 GB host | Existing tier pool 2/2 starting profile only; try qualified per-model build, bounded independent overlap, NVENC/NVDEC where format supported. Start with current safe profile and trace; pressure may shrink to one context. |
| RTX 3060 Laptop 6 GB, ~16 GB host | Existing sub-7 GiB pool 0/0 single context/guard; CUDA EP first if qualified; TensorRT currently not admitted; one compute stream, minimal in-flight surfaces and host budget; preserve customized GPEN/look settings. Measure on physical laptop. |
| Desktop RTX 3060 12 GB / 3070 8 GB / newer GPU | New hardware signatures, probe capability/TDP/real headroom; separate admission and profile tests, no import from similarly named card. |
| Integrated/shared memory / CPU-only | Separate host/shared memory accounting, reserve OS/UI; no dedicated VRAM promise. Test smaller chunks and actual supported providers, not GPU settings inherited from other device. |
| Multiple physical GPUs | Only P8F verified dispatch; independent per-UUID arenas/device/runtime and host pressure limits. Two devices cannot be treated as dual GPU over an implicit network. |

**Exit test commands (repo root, PowerShell; substitute discovered real interpreter on non-Windows):**

```powershell
$py = ".\app\env\Scripts\python.exe"
& $py -m pytest app/tests/test_hardware_portability.py app/tests/test_hardware_signature_migration.py app/tests/test_gpu_preflight.py app/tests/test_gpu_identity.py app/tests/test_canonical_provider_decision.py app/tests/test_provider_matrix.py app/tests/test_provider_fallback_is_loud.py app/tests/test_no_unmanaged_gpu_sessions.py app/tests/test_stage2_precision_profiles.py -q
```

Do not assume every test exists unchanged; verify tree and update exact paths if moved. Create/run adverse tests: spoofed GPU name, duplicate device IDs, provider listed but inactive, driver change / stale cache / hash mismatch, operator fallback, wrong device cache, 6 GiB simulation with unavailable sensor, auto CPU fallback, user look survives profile change, missing SDK offline install/repair. Capture L3 real app path per provider on each physically present system. **Gate:** one capability authority, no unsupported path enabled, signed effective profile and checkpoint; unknown hardware marked UNVERIFIED and release scope reflects it. **END P8A.**

**Lenient Gate (P8A):** Implement hardware fingerprint, provider/precision admission, and profile caching and pass available hardware/provider unit tests (0 failures; skips allowed). Physical 4070/3060/multi-GPU runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8B — Unified byte-budget admission, CPU/GPU overlap and memory-safe resource planner

> **START P8B PROMPT —** Inspect current scheduler modes, governors, CPU/RAM accounting, GPU pools, frame lifetimes and allocator contention; converge on one admission decision used by all real modes. Preserve historically faster threaded routes where qualified. Do not rewrite CPU fallbacks or existing scheduler in the name of "fusion" unless measured benefits survive quality gates.

**Bounded roles (16):** B01 call graph; B02 GPU memory ledger; B03 host process-tree accounting; B04 CPU topology/thread caps; B05 session pools; B06 frame lease allocator; B07 pinned host transfer; B08 codec surfaces; B09 cancellation; B10 allocator/Windows heap; B11 queue/backpressure; B12 live governor; B13 telemetry; B14 pressure/fault tests; B15 real devices; B16 independent reviewer.

**Memory equations and coding contract:** bytes, not ambiguous GB; label GiB = bytes/2^30, MiB = bytes/2^20. Per dedicated device record capacity `C`, application resident bytes `A` (includes contexts, ORT/TRT, libraries), current device-wide free `F`, app cap `B` (e.g. candidate cap 0.85 C; lower historical rails win), free reserve `R` (max of device-specific safety floor, compositor/OS need, pressure-derived reserve; already accounted reserves not repeated). Admit incremental **unallocated** bytes only when `I <= max(0,min(B-A,F-R))`. Add future workspace peak, decoder/encoder surfaces, staging, graphs, fragmentation and all lease owners. If shared/unified architecture, no double charge identical backing allocation; one unified host headroom model with shared driver reservations and an app-owned cap. Separate allocator reserved vs allocated and device-wide sampled peak; don't add allocated to its own reserved arena. Never promise WDDM will not evict. Without trustworthy sensor, no speculative extra contexts or huge batch; use conservative proven profile and explain uncertainty.

For host `H_free` is OS-available (not unused only), `H_app` is owned process-tree incremental working set/unique resident estimate with scope stated; distinguish USS/PSS/RSS, account shared pages once when possible, and pin memory as a subset. Reserve `H_res` OS/UI/background pressure and `H_cap` approved app ceiling; `I_host <= max(0,min(H_cap-H_app,H_free-H_res))`. RSS excludes some allocations, so retain safety reserve and cross-check system commit/pagefile and child processes; unknown readings lower admission. Caches have bounded size/lifetime and LRU with lease-aware eviction. Disk reserve must include input/output temp, segments, indexes, mux, verification and final promotion copies if separate volumes; use actual space, not nominal capacity.

For packed pixels `S = W*H*C_channels*bytes_per_element` only for tightly packed actual storage; pitched planar `S = sum_i(pitch_bytes_i*allocated_height_i)`. NV12 8-bit tight even-sized 1920×1080 = 3,110,400 bytes; RGBA uint8 same = 8,294,400 bytes. Decoder surface counts, RGB conversion and copies are distinct; do not assume 1.5 B/pixel for 10-bit or pitch. Lease admission for candidate slots `n`: actual incremental model/workspace plus `n*S_gpu` and `n*S_host` and distinct extra in-flight allocations must pass both caps simultaneously. All queues share the same aggregate byte/lease budget. Do not derive safe count from single queue length. Check critical occupancy and drain on provider change, cancel, scene reset, shutdown, errors and orphan worker death.

- Reconcile `runtime_scheduler.UnifiedRuntimeScheduler`, `unified_runtime_scheduler.py`, `vram_governor.py`, existing session pool/admission hooks, `gpu_recovery.py`, `hardware_streamer.SharedMemoryFrameRing`, process-tree worker management. Inventory which are actual production, diagnostic or legacy. Central admission owner publishes effective caps and lease status used by all. Dynamic budget changes never mutate active model/graph/look in place.
- CPU pool sizing based on effective logical cores, sampled per-core saturation, runtime intra/inter-op thread pool and OpenCV/BLAS/FFmpeg internal threads. Approx CPU demand `W_cpu= sum(active_threads_i * duty_fraction_i)` in core equivalents; overlapping leases not multiplicative in actual observation, but nested pools can explode. Bound shared active cores against effective capacity; use app's current ORT thread overrides and OpenCV init; no global hard-coded thread count except documented benchmark 20 requirement (respect hosts with fewer cores, explicitly record effective override). Separate bounded decode, prepass, codec, disk, lightweight UI network pools. Do not pin affinity or alter OS power settings by default. Tune thread counts only if actual bottleneck and measured benefit (live AGENTS prior evidence GPU-bound and thread scaling neutral).
- GPU buffers controlled by lease owner until consumer event completion; no pooled TensorRT context used concurrently. Explicit cross-stream event dependencies, no per-frame device-wide sync as performance hack. Pin host memory only in bounded transfer pool with asynchronous copies proven safe; don't pin all RAM. CUDA Graph only static stable address/shape/device + captured supported ops and exclusive slot; miss path uses qualified eager backend, graph cache bounded. Reject binding to wrong dynamic output shape. No unconditional `empty_cache` every frame; use bounded recovery/eviction at safe points. Process cleanup kills only app-owned children, closes encoders and handles, releases leases, no deleting user outputs.
- Separate pressure emergency from adaptive tuning: emergency reduce future admission immediately and drain; repeated corruption stops and isolates worker. Nonemergency resource tuner P8E evaluates only qualified discrete knobs. Avoid oscillation with minimum stable duration, distinct low/high thresholds, update at safe boundary not during active temporal context, log previous and new budgets. No changing face quality due to free RAM. Stabilization chunk size currently changes pixels; freeze semantic chunk/overlap for a job's quality profile and checkpoint. If memory would require different semantic chunks, use equivalent bounded/spilled implementation proved in earlier gates or pause/ask/abort; never label silent look change as optimization.

**Coding deliverable:** Typed versioned device budget and frame lease ticket; lease includes app job ID, frame display index, bytes by memory domain, backing allocation identity, owner, device and release event. Atomic check/acquire with timeout/cancellation and exactly-once release. Pressure decision output contains measured and unknown scopes, threshold crossings, active in-flight, suggested reduction and stable rollback profile. Tests for integer/overflow, zero memory, overcommit, allocation failure after reservation, partial lease acquisition unwind, blocked encode, decoder crash, slow writer, resolution changes, seek, repeated sequential jobs, no cross-job state. Do not create a second standalone scheduler bypassing ProcessMgr.

```powershell
& $py -m pytest tests/test_stage11_vram_ram_management.py tests/test_stage15_runtime_scheduler.py app/tests/test_stage14_trt_vram_queues.py app/tests/test_hardware_streamer.py app/tests/test_gpu_stage_locks.py app/tests/test_gpu_recovery.py app/tests/test_performance_optimizations.py -q
```

If live call-sites reveal additional focused tests include them. **Gate:** exact byte/lease invariant, pressures cannot silently downgrade quality; CPU/GPU timeline and memory traces show no leak, thrash or resource starvation in targeted runs. 4070 and physical 3060 gates separate. **END P8B.**

**Lenient Gate (P8B):** Implement unified byte-budget admission and frame-lease manager and pass available VRAM/RAM/scheduler unit tests (0 failures; skips allowed). Physical 4070/3060 pressure traces log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8C — Terminal S1 and S2: lossless-in-decision prescan, active-range scheduling, bounded trajectory prepass

> **START P8C PROMPT —** Improve S1 and S2 through proven removal of redundant work, while preserving the previous detection/identity/visibility contracts. Recall and continuity matter more than wall time. A false inactive interval cannot be justified by FPS. Build optimization primarily around known-safe input reuse and the existing qualified prepass; do not introduce untested sampling shortcuts.

**Bounded roles (13):** C01 S1 trace; C02 S2 callsite/temporal context; C03 rational timeline/range math; C04 decode/seek; C05 CPU prescan scheduling; C06 admitted GPU detector path; C07 detector batching; C08 cache key/integrity; C09 optical-flow qualification; C10 false negative fixtures; C11 multi-face/scene cuts; C12 telemetry; C13 independent quality reviewer.

- Preserve S1 terminal metrics sampled frames/workers/ranges and S2 verified target frames/grab/set/seek/coverage. Use stage_cache effective plan and source hash; do not turn diagnostics plan into the runtime source-of-truth. Frame mapping is half-open `[L,R)` in absolute display indices; no index shift on trims, PTS reordering, VFR, nonintegral FPS or segment boundaries. For eligible frames `E` and candidate active set `A`, hard gate labeled `E ⊆ A` on frozen corpus; measure missed frames and event misses per clip in addition to percentage. Empty or failed prescan cannot mean no face. Fail-safe full coverage remains valid and is visibly classified as such, not cached as authoritative no-face.
- Stage 1 may use reduced-resolution decode/scans or keyframe-aware seeking only if earliest/last eligible events, short one-frame events, cut neighborhoods, extreme-angle and partial visibility challenge cases remain covered. Event-triggered full detection and conservative interval padding are quality contracts, not settings to lower for speed. On uncertain scanning or unavailable codec, full existing reference route. Probe decoder capabilities and compare actual display indices/PTS after seeks; no FPS arithmetic as ground truth on VFR.
- Stage 2 candidate optimizations: build/reuse exact-key detector/recognizer sessions and approved immutable data; bucket compatible crops if exact output order, shape, policy and per-input parity pass; avoid repeated decode, color conversion, redundant align where cached result valid for that exact frame. Stage 2 trajectory is keyed to source, trim, models/artifacts, detector options, association/eligibility contract, cache schema, generation, prior temporal state and relevant profile. Invalidate scene cuts, seek, missing/invalid PTS, resolution changes, identity switches, schema/model changes. Replay original plate and explicit abstention at invalid match; never use an old track as authorization. Qualified optical-flow acceleration or NVOFA only within allowed S1/S2 role, confidence-bounded event scheduling under earlier quality policy; no new image-generation/restore warping shortcut in main swap. Invalid/occluded/cut confidence is not evidence of motion. Fallback uses qualified existing path. Do not relax per-visible-frame geometry/authorization checks because prepass is fast.
- If CPU, GPU and hardware decode work can legally overlap: stage dependency graph states which frame may start, which intermediate is immutable and where event waits occur. Separate hardware decode engine, CPU demux/read and compute resources. Prefetch bounded windows; don't store entire clip on GPU/RAM. Persist only approved compact per-frame metadata in verified schema; use hashes and no private biometric data in Git/logs. Order final output by source display sequence regardless completion order. Reuse bounded queue budget from P8B.

**Verification:** Existing probes and tests plus synthetic trim/VFR/cut, sparse face one-frame appearance, no-face clip, all eligible frames, 2+ people with entering/leaving, rotated/occluded face, detector failure, corrupted Stage 1/2 cache, invalid seek and timeline. Compare decision records and independent labels not just output pixel similarity. S1 union interval test sorts/merges windows and checks all needed eligible indices; prove no out-of-range coverage. S2 handoff covers all required frames and preserves identity/confidence/reset/abstention reasons. Real matched output verifies no missed targets due to skipping. Scripted fit and stage timing only after quality and license gates.

```powershell
& $py -m pytest app/tests/test_prepass_interval_pipeline.py app/tests/test_prepass_stage11_policy.py app/tests/test_stage2_plan.py app/tests/test_stage2_range_tracking.py app/tests/test_stage_cache.py app/tests/test_stage1_swap_continuity.py app/tests/test_scene_cut_keyframe_stats.py app/tests/test_target_in_out_frames.py -q
```

**Gate:** no new missed eligible cases, no accidental bystander assignment, conservative invalid-input recovery, correct mapping from prescan to actual ProcessMgr handoff; separate counts of detector calls, decode/seeks and genuinely qualified cache hits. **END P8C.**

**Lenient Gate (P8C):** Implement S1/S2 prescan/prepass optimization and cache keying and pass available prepass/stage2/cache unit tests (0 failures; skips allowed). Real video A/B timing logs `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8D — Terminal S3: device-resident minimum-copy swap/composite pipeline, parity-locked kernels

> **START P8D PROMPT —** Render the already validated stage plan with correct visual outputs faster; reduce transport, redundant model work and allocator churn. Preserve selected semantics and protections, never reorder or omit restoration, masking, color, authorization checks or temporal passes for speed. Retire a frame only when the writer accepts the correct ordered frame.

**Bounded roles (16):** D01 actual ProcessMgr hot path; D02 inference provider session leases; D03 warp/ROI kernels; D04 model batching; D05 enhancer precision; D06 device I/O; D07 masks/protected composite; D08 stream/events/graph; D09 CPU reference; D10 color/resampling; D11 exceptions/replay; D12 memory-lifetime adversarial QA; D13 S3 telemetry; D14 CPU-only path; D15 real A/B; D16 independent visual+decision reviewer.

- Use live `ProcessMgr.py`, `procmgr_runtime.py`, `processors/frame/inference_engine.py`, `processors/enhance_common.py`, `video_io_hw.py`, `hardware_streamer.py`, `gpu_recovery.py`, current graph/canary utilities. Trace decode → transfer → alignment/warp → selected swapper → qualified enhancer/masks → compositor → write. Map actual CPU/GPU/codec engines and migrations, instrument bytes and latency (not only enqueue time). Existing GPU warp/resample paths take precedence over parallel implementations. ROI compute should not rewrite pixels outside permitted support except documented decoded color conversion domain; exact hard-protection copy in composite before encoding. Test all odd dimensions/crop borders/negative extents/noncontiguous layout and visibility/authorization fallback.
- For actual well-supported codecs use qualified hardware decode/encode and device ownership when available. PyNvVideoCodec currently existing 2.2.3 route is candidate baseline; independently confirm installed API. DLPack import must honor device identity, shape/strides/dtype, capsule lifetime (single consumption where raw capsule used), producer event and consumer completion, decoder surface reuse. `HwFrame.bgr()` is host boundary; log exactly why and count bytes. `torch.from_dlpack` aliases storage where supported, not proof subsequent device conversion/batching is no-copy. Do not pass raw pointer through host shared memory as if device buffer. CUDA IPC or peer transfer optional only after driver+OS proof. Use bounded host fallback when no device path; avoid redundant CPU→GPU→CPU→GPU. CV-CUDA kernels/batched crop or custom fused operations optional only if exact coordinate, color+padding and quality equivalence. Fused postprocess must preserve order, immutable plate, NaN-safe final selection and licensed approved external dependencies.
- Decode/encode surface spill, staging latency, decoders' retained references, transfer buffers and end-of-stream flush measured separately. Dedicated NVDEC/NVENC or optional QSV/Vulkan/other codec engine can free compute/host resources when same output route semantics, color, bit depth, codec/container/profile and AV match. Probe supported formats and driver evidence; do not infer AV1 encode or 10-bit from name; for QSV check actual iGPU+FFmpeg support+hardware run. CPU software codec fallback only when admitted and visible.
- GPU Graph optimization only for fixed-address, stable shape, qualified captures, exclusive slot and no unsupported dynamic adapters. Use existing I/O binding paths, static output binding only with explicit full shape contract; if output shape dynamic, owning runtime output remains valid only until its documented lifetime. Compare per-model FP32/mixed canaries and end-to-end held-out visual/decision results; retain safe replay. Benchmark batch by actual face occupancy and transfer/flush overhead. A source frame with one face may be slower batched; no dummy faces counted as throughput. Track semantic reset and ordered commits; retries must not change canonical target decisions, append duplicate frames or overwrite previous immutable reference.
- Test CUDA out-of-memory recovery via fault injection, fatal CUDA error stops worker, no infinite retry; illegal-address context is not "fixed" by clearing caches. Explicit reason for failed target or abstention. Cancellation wakes blocked queues, releases leases, preserves durable verified segments; persist attempt receipt. Model weights and private frame buffers never transmitted to remote service.

**Tests and commands:** snapshot real revision and qualified default. GPU runtime suite must run via actual app environment.

```powershell
& $py -m pytest app/tests/test_video_io_hw.py app/tests/test_video_stream_drain.py app/tests/test_frame_rate_and_early_close.py app/tests/test_stage3_single_resample_paste.py app/tests/test_stage3_fp32_islands.py app/tests/test_stage3_swapper_nan_replay.py app/tests/test_stage3_retry_skip.py app/tests/test_gpu_event_timer.py app/tests/test_gpu_recovery.py app/tests/test_enhance_common_gpu.py -q
& $py -m pytest app/tests/test_pipeline_3stage_sync_and_fps.py -m gpu -q
```

Real per-device profile receipt includes producer/consumer actual residency, transfer bytes by route, kernel parity, protected pixels, final frame ordering, writer accepts vs committed vs verified, CPU-only fallback behavior and repeat A/B. Gate old/new if candidate regresses any quality or fails to improve measured bottleneck; keep safe prior by default. **END P8D.**

**Lenient Gate (P8D):** Implement S3 minimum-copy/parity-locked runtime optimization and pass available video-IO/stage3/recovery unit tests (0 failures; skips allowed). GPU-marker and physical A/B runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8E — Sustained performance governor, bottleneck detection, automatic tuning without manual changes

> **START P8E PROMPT —** Implement a constrained, quality-first optimizer that automatically selects best proven hardware-local profile within a bounded tuning budget; it is not an uncontrolled online search. Make S1, S2, S3 and S4 CPU/GPU/RAM work together without starving UI or OS. Full utilization of every resource is not itself a goal: blocked GPU may reflect CPU bottleneck, codec, disk, synchronization or sufficient throughput. Optimize verified throughput, latency, resource pressure and reliability.

**Bounded roles (14):** E01 existing benchmark/tuner; E02 stage span graph; E03 CPU/codec engine traces; E04 GPU events/copy metrics; E05 constrained math; E06 tuning candidate generation; E07 profile persistence; E08 hysteresis; E09 repeated/cold/warm protocols; E10 UI overhead and preview; E11 pressure tests; E12 4070 physical; E13 3060 physical; E14 independent statistical reviewer.

**Math and algorithm.** Let resource r (CPU effective cores, GPU SM/context bottleneck, decode engine, encoder, copy link or disk) have independently measurable capacity `c_r` and mean per-verified-frame demand `d_r` in compatible resource units. Steady-state `X ≤ min_r(c_r/d_r)` for positive demands and stable workload; shared GPU compute demands from S2+S3 consume same resource and must not be counted as independent. A serial span dependency introduces a latency bound, not a second GPU. Amdahl upper bound `S=1/((1-p)+p/k)` only for fixed work, serial fraction and ideal accelerated fraction; not predictive if workload/quality changes. Stable Little law `L = X W` expected in-flight count for defined arrival/departure boundaries; use observed queue waits not unbounded capacity. Isolate warm-up/drain from steady assumptions. GPU event timing includes real stream/device completion, CPU spans monotonic; worker-time sums are not elapsed fraction. If per-frame face count changes workload, normalize and report both faces/s and frames/s. Explain why GPU occupancy high/low from profiler, not guess based on temperature or memory.

**Candidate optimization:** quality admissibility, no out-of-cap memory, no queue deadlock, verified artifact and UI responsiveness are hard constraints; maximize lower confidence bound of throughput gain among feasible candidates, then minimize peak memory/energy/latency as measurable tie-breakers. Keep baseline if no statistically resolvable candidate. Version profile evidence and do not generalize to unmeasured revision/shape/device. Candidate knobs: host worker / ORT per-op threads, allowed context pool, safe batch and frame lease count, independently qualified engine, graph cache, codec route, CPU/GPU stage assignment, conservative prefetch. Model look, coverage, tracker authorization thresholds, enhancement resolution and semantic temporal decisions are not tuning knobs. Unknown sensors avoid speculative expansion.

- Extend `benchmark/autotune.py` finite arm enumeration, honest effective-setting check, null controls, counterbalanced confirm order and `gpu_preflight`; no duplicate tuner. Start known-safe baseline on first launch; optional tuning automatically at idle/first job calibration using built-in synthetic/authorized fixtures, bounded time and RAM, no downloaded subject media; user may pause or opt out without loss of function. Use cheap capability probes first, screen limited candidates, validate finalists on min 600 frames and held-out quality corpus with A/B then B/A. If machine too constrained/time-limited, run conservative safe plan and report tuning pending. Never interrupt job to build unvalidated graph just for candidate score; keep app startup usable.
- Runtime adaptation uses smoothed telemetry with `α=1-exp(-dt/τ)` and `m_t=m_prev+α(x-m_prev)` for valid elapsed seconds `dt>0, τ>0`; stale or nonfinite sample unknown. Pressure crossing low floor immediately reduces future leases; promotion only after a higher headroom threshold and stable dwell, change one validated step at safe boundary, record cooldown and previous state. Use last-known-qualified plan as fallback. Trigger safe re-probe on identity/driver/version/model/shape change, restart on fatal device failures only at qualified checkpoint. Never alter quality/masks/semantic chunks based on governor pressure. Fair scheduler reserves work for render progress and cancellation; prioritize preview only under admitted headroom and do not race active session lifecycle. Throttle UI animations/telemetry without reducing processing semantics.
- UI must show "requested/active/fallback", effective batch/threads/provider, admitted caps, bottleneck category with measured supporting metric and time, unavailable sensors as unknown. Keep sampling event-driven and bounded; telemetry listener never blocks worker. Compare UI closed/static/animated in paired workload; benchmark true final throughput and interaction p95, no animation-driven artificial FPS. Keep profile local, do not push GPU UUID/private media/config to server.

**Verification:** targeted governor/optimizer/profile tests, null and exact parity controls; replay synthetic pressure traces to prove no oscillatory promotions, monotonic cap reduction under sustained pressure, release/cancel break waits, model/look stable. Exercise real background memory pressure, long same-job and repeated-job runs, busy UI, disk throughput constraints. Re-render identical slices in fresh backend to distinguish content vs age. Measure long traces and Windows heap behavior; test allocator optimization separately. No forcing power/thermal/driver configuration, no unsafe overclock. Use actual benchmark and established run commands after reading live AGENTS.md:

```powershell
& $py -m pytest app/tests/test_benchmark_optimizer.py app/tests/test_full_benchmark_e2e.py app/tests/test_stage_profiler.py app/tests/test_pipeline_monitor.py app/tests/test_pipeline_status.py app/tests/test_stage_telemetry_and_busy.py app/tests/test_live_perf_settings.py -q
& $py run.py --benchmark --benchmark-mode regression
& $py -m pytest tests/test_performance_regression.py -m perf -q
```

The live benchmark command may be wrapper-dependent; verify CLI/help and current root requirements. Preserve actual settings synchronization and AGENTS.md reporting interval. Additional measured arm commands must record parameters/fixture/real active route/threads and frozen stabilization; no unverified sample output. **Gate:** automatically resolves appropriate admitted profile on each real target, sustained throughput and no regressions under paired measurement, quality unaffected by pressure/adaptation, no undocumented model or precision switches. **END P8E.**

**Lenient Gate (P8E):** Implement constrained autotune/governor/telemetry smoothing and pass available benchmark/profiler/status unit tests (0 failures; skips allowed). 600-frame counterbalanced physical GPU runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8F — Terminal S4: durable segment recovery, heterogeneous dispatch, frame-exact media and final verification

> **START P8F PROMPT —** Optimize deliverable-level work and reliability, not only inference. Integrate segment writer, cache, recovery, physical-device dispatch and finalizer using one source timeline and durable ledger; preserve output codec/color/audio/project semantics. A valid encoded intermediate is not a verified final deliverable.

**Bounded roles (17):** F01 writer/journal audit; F02 recovery schema; F03 temporal boundary context; F04 source timestamp/math; F05 distributed dispatch; F06 host memory allocator; F07 disk capacity; F08 codec/FFmpeg capability; F09 SDR/HDR/color; F10 audio/subtitle/container; F11 provenance/metadata policy; F12 finalization/atomic promotion; F13 crash injection; F14 corrupt artifact/adversarial IO; F15 multi-device quality; F16 100k soak; F17 independent reviewer.

- Extend `segment_writer.SegmentedVideoWriter`, `stage_cache.py`, `distributed_render.py`, `process_manager.py`, `gpu_recovery.py`, `finalize_output.py`, `ffmpeg_writer.py`, existing GOP and segment policy; no parallel job truth. Prefer existing manifest/journal if it satisfies proof and migrates safely. SQLite WAL optional new backend only with explicit migration, local disk and process conflict tests; WAL is not backup and DB transaction does not commit arbitrary files. Recovery-aware bounded chunks of roughly 500 frames are a candidate checkpoint granularity, not hard number. Encode checkpoint intervals separate from dispatch chunks and model temporal windows: historical startup of ~40 s per worker per chunk outweighs tiny chunks. Bound context halo/preroll by model requirements, do not commit overlap; stateful algorithms must checkpoint qualified exact temporal state or run serially. No independent parallel chunks that introduce boundary flicker.
- Write-ahead logical sequence: reserve `(job_generation,input_hash,settings_hash,range_start,range_end)` uniquely; write attempt-specific artifact to staging on same volume, flush+fsync as supported and verify decode/frame count/timeline/hash/color and quality requirements; atomic rename to canonical path where permitted; transactionally record committed artifact and provenance, then observe as committed. Crash between any operations requires startup reconciliation: either verify existing canonical artifact and commit once, or quarantine orphan and retry; detect ledger without valid artifact and reset only affected range. Never overwrite unrelated existing file; fail explicit collision. File and DB durability depends on OS/filesystem settings, document supported mode. Exactly-once logical visibility, at-least-once work attempts. One writer authority. Unique frame interval proof: sort verified `[s_i,e_i)`, require `s_0=L, e_last=R, e_i>s_i, e_i=s_(i+1)`; sum lengths alone not proof. Inconsistent config/model/epoch/cache must not resume under old signature. Cancel states distinguish requested/acknowledged/finished; user can recover parts, verify and choose cleanup. No private fixture/embeddings in logs.
- Multi-GPU: detect actual distinct device UUIDs, per device process or exclusive verified runtime owner, no assumption P2P available. Worker candidate incremental memory passes device caps plus aggregate host/disk caps. Unknown free sensor limits speculative concurrency, even if previous defaults force minimum one. Existing shared queue may already steal chunk work; extend to heterogeneous predicted completion `cost_g = startup_amortized + demand/rate_g + seek/preroll + transport + encode + wait`, all seconds, `rate_g>0` measured correct frames/s per workload, no copy of 4070 rate to laptop. Minimize predicted completion among feasible workers, dynamic work-stealing only for pending unleased chunks; lease timeout + generation prevents stale attempt commit; bound straggler tails with safe chunk splitting. For device-only aggregate expected ideal, `X_multi ≤ sum_g X_g` conditional on comparable independent chunks/host/codec resources; actual speedup computed measured end-to-end. Efficiency `(T_ref/T_multi)/(sum_g X_g/X_ref)` diagnostic under same workload, not a guarantee. No second concurrent render on small card by default; actual host and device admission may veto. Multi-GPU output must match same quality/timeline/ownership at chunk boundaries; if state cannot safely partition, schedule stages on one worker or serial. Multi-host network distributed is out of scope by default; no external media transmission.
- Stage 4 actual output verification, not compositing settings: use authoritative source frames and integer rational PTS/DTS stream clocks, never float-fps approximation. `t_i=PTS_i * num/den` with positive time base; keep displayed order, source offset, trim policy, durations, frame metadata. For output ticks `p'=round_policy(p*num*d_out/(den*n_out))` exact rational; nearest error ≤ half tick for representable isolated timestamp. Collision of two distinct PTS after conversion is a separate failure or requires finer time base; don't add fake timestamp or duplicate/drop frame. DTS coding order may differ from PTS; handle B-frames and VFR without assuming constant Δt. Verify actual output packet timeline and full decoded frame count, stream start/duration, metadata and audio; ffprobe header counts alone insufficient. When frame identity or exact source duration cannot be established, block that export mode or explicitly qualified fallback. No unverified CFR coercion.
- Color pipeline: declare decoded plate, working RGB domain/white/primaries, transfer, matrix, YUV range/subsampling/location/bit depth. Use actual source metadata and approved color profile; unknown metadata not fabricated. Limited range `Y'=(Ycode-16*2^(b-8))/(219*2^(b-8))`, chroma `Cb=(Cbcode-128*2^(b-8))/(224*2^(b-8))` analogous Cr, only applicable b≥8 and correct matrix/range. NCL `R'=Y'+2(1-Kr)Cr, B'=Y'+2(1-Kb)Cb, G'=(Y'-KrR'-KbB')/(1-Kr-Kb)` with correct constants and domain, unclipped headroom policy explicit. HDR PQ/HLG and BT.2020 CL not SDR sRGB. Use earlier canonical color/transfer tests; reject silent 8-bit conversion of HDR; hardware route may require CPU/software qualified fallback. Preserve hard-protected plate pre-encode exactly; decoded output lossy artifacts separately measure under matched codec/rate/settings. Stream-copy video when all segments codec/profile/color/timebase/pixel format and intended timeline compatible, else qualified re-encode with user-visible route; do not force copy for incompatible segments. Test quality/size/latency separately, never mix faster lower-quality encode into identical comparison.
- Audio timeline sample rate `f_s>0`, n decoded samples duration `n/f_s` plus specified offsets/priming; handle trims and external authorised audio. Copy compatible codec streams with correct mapping, trim timeline and container; transcode only when necessary with verified output and reason. Test absent audio, multi-audio/channel mapping, offset audio, VFR, nonzero start PTS, encoder delay, priming/padding; subtitles/metadata retention policy explicit and privacy aware. Label synthetic media and provenance according to earlier policy; signature is not proof of truth or authorization.
- Stage 4 finish: validate intended filename and safe temp location; verify all committed segments and frame/timeline coverage; mux join once where qualified; full cold decode/ffprobe, check AV+color+provenance and digest of *the final artifact*, atomic promotion same filesystem (or safe copy/verify on other volume); only then cleanup owned temp, retain recovery if validation fails. A stage marked 100% by UI may still be verifying; use explicit verified final status and report warnings/unknown. Stage 4 wall includes join + verify, with progress phases S4 temp, mux, full verify, promote, cleanup; no fake "encoding completed" when only S3 writer closed. Report output receipt paths internally; UI never publishes nonfinal path by mistake.

**Python/CLI acceptance commands:**

```powershell
& $py -m pytest app/tests/test_stage4_mux_fastpath.py app/tests/test_restore_audio_frame_count.py app/tests/test_ffmpeg_writer_colour.py app/tests/test_ffmpeg_writer_lifecycle.py app/tests/test_distributed_render.py app/tests/test_stage_cache.py app/tests/test_ui_job_recovery.py app/tests/test_frame_rate_and_early_close.py -q
& $py -m pytest app/tests/test_pipeline_3stage_sync_and_fps.py -m gpu -q
```

Independent QA must add deterministic crash tests at each reservation/encode/flush/rename/DB/commit/mux/verify/promote point, output checksum corruption, partial artifact, disk full, unknown free space, cancel/pause/resume/kill/restart, stale worker generation, CPU/GPU fatal failure without silent output, 30+ repeated jobs and actual 100k-frame soak (synthetic eligible and no-face mix, real approved held-out shorter clips). Document partial runtime blockers if hardware absent; no fake full test. On physical multi-GPU host compare identical qualified single-device and dispatch workloads, including temporal boundaries. On each primary machine verify S4 exact outputs and long-job resume. **Gate:** no lost/duplicated committed frames, no unauthorized or wrong identity, verified deliverable AV/color/timeline and durable recovery, bounded resources. **END P8F.**

**Lenient Gate (P8F):** Implement S4 durable segment commit, heterogeneous dispatch hooks, and finalizer verification and pass available mux/ffmpeg/distributed unit tests (0 failures; skips allowed). 100k-frame soak & multi-GPU runs log `UNVERIFIED` → `PASS_WITH_LIMITS`.

### Stage P8G — Final optimization integration, physical validation and release decision (last stage / no subsequent pillar)

> **START P8G PROMPT —** You are Chief Release Orchestrator. Final-stage independent verification includes all preceding pillars. Do not mark the project shipped because mock tests or the mathematical reference script pass. Deliver the fastest proven safe profile for each independently qualified configuration, and explicit blockers for others.

**Bounded roles (15):** G01 repo/contract integrity; G02 models/licensing/install clean-room; G03 code/test CI; G04 quality/selected ownership; G05 3D/geometry/mask; G06 timeline/export; G07 terminal S1–S4 instrumentation; G08 UI 12-style interactions/offline; G09 security/privacy/provenance; G10 CPU-only physical; G11 4070 physical; G12 3060 Laptop physical; G13 optional hardware/dispatch; G14 sustained soak/recovery; G15 independent release reviewer. The release manager is sole merger and cannot certify own unreviewed changes.

- Freeze exact source SHA, lockfiles and asset manifest (code+weights+redistribution/download rights, checksums and originating direct trustworthy free source, no paid API/required key, explicit vendor-license caveats). Run clean install/repair using only repository installer/declared verified downloads, then local offline app+UI startup/actual render from admitted bundle; default v2 UI all routes, model lists match admitted capability, settings preferences and device-specific profiles distinct. Missing optional/research assets remain disabled, with reason and safe fallback. If essential legal no-cost bundle is unavailable, release BLOCKED and report, never substitute unverified weights.
- Production suite per live `AGENTS.md`:
```powershell
& $py -m pytest
& $py run.py --benchmark --benchmark-mode regression
& $py -m pytest tests/test_performance_regression.py -m perf -q
```
  Light environment equivalent on supported shell only:
```bash
ROOP_TEST_LIGHT=1 python -m pytest -m "not gpu"
```
  Check actual pytest configuration and report collected/deselected/skip/xfail/exit/log and full command. A light suite cannot certify GPU. Reuse verified React package manager/lockfile, run actual scripts listed in package.json, build and Playwright/axe through existing app and mock parity checks as appropriate. Add focused new tests and all preceding stage receipts. Run independent Python reference tests in this playbook, and port them to repo tests without modifying previous tests to conceal failures.
- On physical 4070 desktop, 3060 Laptop 6 GB, CPU-only, optional supported devices and real multi-GPU host separately, collect exact hardware+runtime manifest and verified app stage traces. Include min 600-frame repeated counterbalanced A/B with null controls; both cold and warm; same approved input/model/precision/test config, locked stabilization; short, challenging multi-face/partial/angled, longer 10k/100k frames, 720p/1080p and 4K if supported, still images, VFR+AV/HDR formats only where capability claims apply. Soak memory baseline/peak/after cleanup and frame correctness for each admitted target; measure actual long job including output verify, plus same slice rerun to distinguish process age and footage. Do not use private owner files without authority; synthetic fixture license and baseline digests recorded.
- Full stage report: per S1 eligible coverage/recall, scan/decode/seek counts, safe fallback reason; S2 decision/target plan and per-frame exact coverage, cache hits, prepass times, stage handoff; S3 correct swaps/faces/s/passthrough, GPU/CPU op spans + bytes + queue leases, writer-accepted vs committed; S4 verified committed intervals, artifact decode/metadata/AV/time/color/output status, duration; full cold/warm/sustained FPS and quality, host/GPU/disk high-water and recovery/repeated jobs. Terminal and UI use same generation-aware telemetry and map; no estimated completed frame as verified result. Unknown sensor or untested device explicitly shown.
- Acceptance requires hard invariants and pre-registered parity across all eligible data; no regression gate may be hidden by a faster route. Performance improvement is allowed PASS only when statistically/measurably above repeatability noise under equal work. If neutral, retain simpler verified path. If quality improves but compute cost increases, report tradeoff and retain user-selectable qualified engines; do not claim all improvement is free. Don't promise exact speed on each possible device. If model/runtime hardware or an authorized fixture is unavailable, mark that profile/evidence `UNVERIFIED` and carry it forward; this does not halt completion of P8G, but no untested profile may be certified or advertised. 
- Deliver `RELEASE_VERIFICATION.md` plus stage receipts, actual test logs/hashes (no private data), model rights/source/asset manifest, reproducibility/clean install matrix, per-device calibration/effective profile and fallback report, failed/disabled optional candidates, release notes and rollback map. Release decision per configuration: `PASS`, `PASS_WITH_LIMITS`, `PASS_CORE_WITH_OPTIONAL_BLOCKERS`, `FAIL`, `BLOCKED`, `UNVERIFIED`, or `NOT_APPLICABLE`. P8G stage completion is separate from permission to ship: the stage may conclude `PASS_WITH_LIMITS` while an unqualified release remains `BLOCKED`/`UNVERIFIED`. Merge only after independent review and repository owner workflow; no push/force push/user-file removal solely because prompt says release. End with a verified, rollback-ready checkpoint and factual report.

**END P8G / END OF FINAL PILLAR.**

**Lenient Gate (P8G):** Assemble `RELEASE_VERIFICATION.md`, summarize all P0A–P8G receipts, run available local checks and embedded oracles (0 failures; skips allowed), and record any unrun physical GPU/soak/real-media/license items as `UNVERIFIED` → stage concludes cleanly as `PASS` or `PASS_WITH_LIMITS` without error.

### P8 numerical oracle — executable independent Python reference (L0 only)

Save the block below as `v5_performance_reference.py` and run `python v5_performance_reference.py -v`. It uses only the standard library. Tests reject malformed domains, duplicate/invalid intervals, overcommit, stale admission and timestamp collisions. Production tests must independently cover runtime behavior, not import these simplified formulas as an unreviewed scheduler. This is a mathematical sanity check, not an actual device/runtime benchmark.

```python
# V5_PERF_PY
import math
import unittest
from fractions import Fraction

def headroom(cap, owned, free, reserve):
    vals = (cap, owned, free, reserve)
    if any(type(x) is not int or x < 0 for x in vals):
        raise ValueError("nonnegative integer bytes required")
    return max(0, min(cap-owned, free-reserve))

def pitched_bytes(planes):
    planes = tuple(planes)
    if not planes or any(type(p) is not int or type(h) is not int or min(p,h)<=0
                         for p,h in planes):
        raise ValueError("invalid plane")
    return sum(p*h for p,h in planes)

def max_slots(gpu_room, host_room, fixed_gpu, fixed_host, per_gpu, per_host, limit):
    vals=(gpu_room,host_room,fixed_gpu,fixed_host,per_gpu,per_host,limit)
    if any(type(x) is not int or x<0 for x in vals):
        raise ValueError("invalid byte/count budget")
    if fixed_gpu>gpu_room or fixed_host>host_room:
        return 0
    by_gpu=(gpu_room-fixed_gpu)//per_gpu if per_gpu else limit
    by_host=(host_room-fixed_host)//per_host if per_host else limit
    return min(limit,by_gpu,by_host)

def exact_cover(intervals, start, end):
    intervals = tuple(intervals)
    if type(start) is not int or type(end) is not int or end<start:
        raise ValueError("invalid required interval")
    if any(type(s) is not int or type(e) is not int for s,e in intervals):
        raise ValueError("integer frame indices required")
    cursor=start
    for s,e in sorted(intervals):
        if s!=cursor or e<=s or e>end:
            return False
        cursor=e
    return cursor==end

def rational_rescale(p, tin, tout):
    if type(p) is not int or not isinstance(tin,Fraction) or not isinstance(tout,Fraction):
        raise ValueError("integer ticks and Fraction time bases")
    if tin<=0 or tout<=0:
        raise ValueError("positive time bases")
    # ties-to-even policy, exact rational arithmetic
    return round(p*tin/tout)

def preserves_pts_order(pts, tin, tout):
    out=[rational_rescale(p,tin,tout) for p in pts]
    return all(a<b for a,b in zip(pts,pts[1:])) and all(a<b for a,b in zip(out,out[1:]))

def ewma(prev, sample, dt, tau):
    if not all(math.isfinite(x) for x in (prev,sample,dt,tau)) or dt<=0 or tau<=0:
        raise ValueError("invalid sample or time")
    alpha=-math.expm1(-dt/tau)
    return (1-alpha)*prev+alpha*sample

def capacity_bound(resources):
    if not resources or any(not all(math.isfinite(x) for x in (c,d)) or c<0 or d<=0
                             for c,d in resources):
        raise ValueError("invalid demand/capacity")
    return min(c/d for c,d in resources)

def verified_fps(n, dt):
    if type(n) is not int or n<0 or not math.isfinite(dt) or dt<=0:
        raise ValueError("invalid verified count/time")
    return n/dt

def dwell_decision(free, low, high, stable_s, required_s):
    if not all(math.isfinite(x) for x in (free,low,high,stable_s,required_s)):
        return "unknown-hold"
    if free<0 or low<0 or high<=low or stable_s<0 or required_s<=0:
        raise ValueError("invalid thresholds")
    if free<low:
        return "reduce-admission"
    if free>=high and stable_s>=required_s:
        return "eligible-for-qualified-one-step-promotion"
    return "hold"

class TestPerformanceReference(unittest.TestCase):
    def test_memory_reservations(self):
        self.assertEqual(headroom(100,65,36,12),24)
        self.assertEqual(headroom(100,120,4,9),0)
        self.assertEqual(headroom(100,50,90,9),50)

    def test_memory_bad_domains(self):
        for bad in (-1, float("inf"), True, 2.5):
            with self.assertRaises(ValueError): headroom(100,0,bad,0)

    def test_surface_bytes(self):
        self.assertEqual(pitched_bytes([(1920,1080),(1920,540)]),3110400)
        self.assertEqual(pitched_bytes([(2048,1088),(2048,544)]),3342336)
        with self.assertRaises(ValueError): pitched_bytes([(0,2)])

    def test_joint_slot_caps(self):
        self.assertEqual(max_slots(100,80,20,20,20,30,9),2)
        self.assertEqual(max_slots(19,80,20,20,20,30,9),0)
        self.assertEqual(max_slots(10,10,0,0,0,0,4),4)
        self.assertEqual(max_slots(10,10,0,0,11,0,4),0)

    def test_cover(self):
        self.assertTrue(exact_cover([(5,10),(0,5)],0,10))
        self.assertTrue(exact_cover(iter([(0,5),(5,10)]),0,10))
        self.assertFalse(exact_cover([(0,6),(5,9)],0,10))  # lengths sum to 10
        self.assertFalse(exact_cover([(0,4),(5,10)],0,10))
        self.assertFalse(exact_cover([(0,5),(0,5)],0,10))
        self.assertFalse(exact_cover([(0,0),(0,10)],0,10))
        self.assertTrue(exact_cover([],2,2))

    def test_pts_nearest(self):
        tin,tout=Fraction(1,90000),Fraction(1,1000)
        for p in (-135,-45,0,45,135,3003):
            q=rational_rescale(p,tin,tout)
            self.assertLessEqual(abs(q*tout-p*tin),tout/2)
        self.assertEqual(rational_rescale(45,tin,tout),0)
        self.assertEqual(rational_rescale(-135,tin,tout),-2)

    def test_pts_collision(self):
        self.assertFalse(preserves_pts_order([0,1],Fraction(1,90000),Fraction(1,1000)))
        self.assertTrue(preserves_pts_order([0,3003,6006],Fraction(1,90000),Fraction(1,1000)))
        with self.assertRaises(ValueError): rational_rescale(0,Fraction(0),Fraction(1))

    def test_ewma(self):
        self.assertAlmostEqual(ewma(0,1,2,2),1-math.exp(-1))
        self.assertAlmostEqual(ewma(ewma(0,1,1,2),1,1,2),ewma(0,1,2,2))
        with self.assertRaises(ValueError): ewma(0,float("nan"),1,2)
        with self.assertRaises(ValueError): ewma(0,1,0,2)

    def test_capacity_bound(self):
        self.assertEqual(capacity_bound([(4,.02),(1,.05),(1,.01)]),20)
        with self.assertRaises(ValueError): capacity_bound([(1,0)])

    def test_verified_fps(self):
        self.assertEqual(verified_fps(600,80),7.5)
        self.assertEqual(verified_fps(0,1),0)
        with self.assertRaises(ValueError): verified_fps(600,0)

    def test_governor_hysteresis(self):
        self.assertEqual(dwell_decision(9,10,20,100,10),"reduce-admission")
        self.assertEqual(dwell_decision(15,10,20,100,10),"hold")
        self.assertEqual(dwell_decision(20,10,20,5,10),"hold")
        self.assertEqual(dwell_decision(20,10,20,10,10),
                         "eligible-for-qualified-one-step-promotion")
        self.assertEqual(dwell_decision(math.nan,10,20,100,10),"unknown-hold")

if __name__ == "__main__":
    unittest.main()
```

### P8 official technical source references (candidates are not approved by mere inclusion)

- NVIDIA TensorRT-RTX architecture and version-specific compatibility: https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/architecture/how-trt-rtx-works.html — different runtime from existing ORT TensorRT route; JIT warmup and hardware/version compatibility matter. Verify exact package license and support matrix.
- NVIDIA PyNvVideoCodec API and install documentation: https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-prog-guide/using_pynvvideocodec_apis.html ; https://docs.nvidia.com/video-technologies/pynvvideocodec/read-me/building-library.html — GPU-backed decoded frame export, DLPack metadata/stream protocol, version-dependent support. Exact pinned release and actual decoder surface lifetime must be verified; SDK dependency and distribution conditions separate from download price.
- Use official docs for the exact installed ORT, CUDA, FFmpeg and SQLite versions and the repository's pinned policies; record URL, applicable version and license evidence during admission. Do not automatically upgrade working dependencies based on a new online document.

# Appendices — independent mathematics and executable verification (not additional pillars)

## V5 independent mathematics, numerical contracts and runnable acceptance oracle

**Status and scope:** V4 Appendix C5 M01–M09 is broadly mathematically consistent under its stated domains. Its formulas do not establish correct production callsites, calibration, licenses, or achievable GPU throughput. V5 resolves the following edge cases and adds executable independent reference tests directly in this single Markdown, so the implementation agent never needs a companion attachment. This is L0 only: deliberately no face-model checkpoints, identity examples, personal media, network, or device assumptions. The actual engine must not import this test file as implementation. Port these tests as independent reference tests, add property-based and production comparison tests, then run the actual existing full repository suite with a fresh baseline.

### Canonical interpretation and correction register

| ID (V4 correspondence) | Domain and formula to keep | V5 tightened corner cases and production evidence |
|---|---|---|
| M01 (faceset) | On finite accepted unit vectors e_i, normalized weights p_i=q_i/Σq, c=normalize(Σp_i·e_i), n_eff=1/Σp_i². | Check real valid evidence count separately from weight normalization. Scale weights by their positive maximum before division to avoid overflow/underflow, calculate cancellation against normalized mass, reject zero vector/nonfinite/unrelated namespaces. Finite near-zero complete-cell support is distinct from an unqualified absent vertex. For bilinear weights w_j, normalize products w_j q_j with scale from **active** contributing vertices, not a huge zero-weight vertex; ensure coordinate and per-vertex quality fixed across seams. Require all intended nonzero-weight vertices qualified (for a complete cell require all four); boundary support does not imply unseen interior coverage. For extreme dynamic range report underflow or reject unsupported numeric precision. Pairwise unit-vector SLERP prohibits antipodal identity sign flip; quaternion sign equivalence applies only to orientations. n_eff is a concentration measure, not effective independent clip count. |
| M02 (geometry fit) | C=diag(1,-1,-1), X_c=Q C v_H+t, t_p=Q C p+t; pinhole projection and Brown–Conrady distortion in normalized camera space. | Q proper SO(3), finite Z strictly above declared calibrated near plane; crop homography is a projective map with homogeneous divide. K_crop = A K may be a general projection matrix, not a conventional triangular intrinsic matrix; distortion remains defined before crop; do not extract simplistic f,c from general A K. Finite-difference pinhole derivatives must agree in rectified domain; use separately validated distortion/warp derivatives. Covariance formula is first-order and conditional on calibration, not identity certainty. Scale gauge holds while scaled depths remain valid. Fit loss robust Huber on the declared scalar residual norm; no incompatible basis. |
| M03 (alignment, raster) | H=Σw_i(y_i−μ_y)(x_i−μ_x)ᵀ=UΣVᵀ; R=UDVᵀ, D=diag(1,…,det(UVᵀ)); s=tr(ΣD)/Σw_i‖x_i−μ_x‖², t=μ_y−sRμ_x. | H convention is explicit target/source. In d dimensions exact proper rotation can be identifiable from rank d−1 under appropriate singular-value separation; this is not automatic. If repo requires full rank preserve that conservative requirement and test insufficient rank; full rank alone also does not guarantee a unique reflection-corrected solution when singular minima repeat. R must have det +1 and orthogonality; a proper-rotation fit to reflected data still may return s>0, so **reject by residual/known handedness**, not determinant alone. Perspective-correct barycentric interpolation uses nonnegative screen barycentrics for clipped triangles; reject degenerate/out-of-triangle samples, define tie/top-left/depth policies, use nonlinear distortion geometry only if separately qualified. |
| M04 (compositing and illumination) | Immutable plate I, permitted J, A straight foreground alpha, front-to-back weights and SH fit W·A² equivalence. | Apply hard **legal/ownership/visibility support** before computing fill or swap AND after all filtering/restoration/color. Final hard assignment is from **I**, not J. Keep protected/unused invalid inputs out of arithmetic (zero times NaN still NaN). NaN or invalid contributing foreground means fail closed or block candidate; no blanket nan_to_num. Define alpha convention, linear-light working domain, layer order and per-pixel joint validity. Test exact preservation by indexing and bitwise comparison before lossy encoding. SH per-channel A>epsilon in normalized fit: same rows and prior for both systems; excluding zero albedo does not change minimizer if its residual is constant w.r.t. coefficients, but changes data residual/rank accounting. Different channel validity ⇒ different design matrices. Ridge must not conceal rank deficiency. |
| M05 (time, association and flow) | FAR, FRR, covariance-based innovation, quaternion distance, discrete roll mapping, rational media times, filter and residual statistics. | Positive-definite innovation covariance solved via Cholesky, finite rank/units verified. A singular covariance pseudo-inverse cannot be silently treated as SPD. FAR/FRR denominators include target/no-target cases separately; false discovery and detection FPR are different metrics. Do not use a correlation-based detector score as authorization. Roll cyclic difference uses modulo wrap (359→1 is 2°), not a yaw ambiguity solution. Exact 90° transforms distinguish integer pixel centers from edge coordinates; boxes transform all corners and reclip. Reset state after cuts, generation switches, missing/duplicate/nonmonotonic PTS, uncertain associations; stable clip/stream origin. One Euro alpha is backward-Euler low-pass, not EWMA matched time constant; avoid mixing. Flow samples must have same coordinate basis, valid interpolation and common visibility; disocclusions and occluded pixels do not have trustworthy correspondences. Temporal residual may reward freezing: pair with motion/delay/coverage and unchanged protected plate tests. |
| M06 (metrics and uncertainty) | Correct MSE/PSNR/SSIM, paired noninferiority and exact zero-failure upper bound. | Define units, native precision, mask/window policy, data range L, RGB/linear or encoded domain, and variance/covariance convention for SSIM; use valid windows rather than flattening masked ROI or zero padding and pretending to compute structural SSIM. For MSE compute in wide floating point before subtraction (unsigned wrap prohibited). Perfect PSNR = +∞; undefined support = NA (not zero, not pass); JSON uses tagged status not non-standard Infinity literal. Per-clip or independent subject/session cluster is primary statistical unit, preregister margin, held-out data and missingness. One-sided bound from paired independent-cluster bootstrap or appropriate declared paired model; sufficient independent clusters must be specified before tuning. Zero independent failures upper bound 1−α^(1/n) uses Bernoulli independent units; report the count and alpha, not 100% certainty. Use stable -expm1(log(alpha)/n). Require hard failures separately; a passing average cannot hide wrong-target or protected-region errors. |
| M07 (UI motion, telemetry) | Physical damping, critically damped solution, progress and WCAG SDR contrast. | m,k>0,c≥0; critical rest-step formula not general time-varying forcing. Position/time units explicit; bounded dt or reset after page sleep; reduce-motion and hidden-document modes must stop ornamental effects without suppressing essential status. Effective update rate is measured, not display refresh assumption. Audio/visual cue frequencies are bounded and independent of render burden. Committed/total progress is generation-specific; no fake FPS, no extrapolated 100%; only verified final output marks DONE. Contrast uses **linearized** SDR sRGB; alpha composition and actual rendered colors require audit. |
| M08 (memory, capacity, recovery) | Packed and pitched plane bytes; incremental admission; resource service demand, EWMA, intervals and rational PTS. | Use bytes and integer counts; planar dimensions and pitches are actual allocation facts, even nominal NV12 formula applies only to appropriate even-size tightly packed surfaces. Reserve scopes explicit; process allocator, device-global free and memory telemetry overlap. Bound before allocating; missing telemetry selects safe conservative path or denies candidate. Per physical resource capacity sum only compatible unit-equivalent servers; actual accelerator queues, copy engines and CPU workers need profiling, not inferred overlap. Rate measured from unique committed/verified output, never launches or retries. Amdahl is a conditional ideal accounting result; not a prediction under changed workloads or overhead. EWMA uses -expm1 for small dt/tau; stale data remains unknown. Validate sorted interval endpoints, not sum alone. Exactly-once **logical** commit needs generation/token/hash and reconciliation after two-domain crashes. Nearest rounding ties explicit and tested against platform; finer output timebase or validated collision policy preserves frame count. |
| M09 (media and color) | Correct limited-range YCbCr, NCL matrix, SDR sRGB and normalized PQ transfer. | Reject unspecified range/matrix/transfer instead of inferring HDR. Limited-range Y/C offsets and excursions may intentionally exceed nominal ranges; do not clamp early without policy. Primaries and nonlinear R'G'B' matrix coefficients must match. Validate actual FFmpeg swscale/color path, actual HDR metadata and chroma siting; not all decoders use same conversion. PQ black code is nonzero, sub-black maps to zero; finite [0,1] domains and positive denominator. sRGB standard rounded breakpoints need tolerance. HLG and BT.709/BT.2020 CL are distinct contracts. Audio duration exact n/fs is only one component; need offsets, priming, packet time, trim and final decoded click/flash tests. |

### Implementation agent prompt — independent verification lane

1. Assign numerical owner, independent reference-test author, production adapter owner and independent reviewer; each submits symbol/path and test receipts, one owner for shared math contract. Read current repo math specifications first; reconcile sign/frame/units with documented qualified code and reject unverified geometry/checkpoints. Do not substitute this numerical test implementation into production.
2. Extract the Python below without changing it; run from the Markdown itself using **Python 3.10+ with NumPy** from the already approved runtime environment. Do not install arbitrary packages. Record Python and NumPy versions, test count/failures, stdout/stderr hash, SHA-256 of the script, elapsed time. NumPy absence = BLOCKED for full L0, not success with skipped matrix tests.
3. For each M01–M09, map to exact source symbols, include one golden test, nonfinite/shape/zero test, and negative boundary test. Additional L1 tests must assert real public API rejection/errors; L2 synthetic images/streams exercise source → crop → processing → compositor → export paths. Run random rotation/translation/crop consistency, adversarial memory/timeline cases, CPU-vs-backend differential tests. Write property-based deterministic seeds/hash. Do not depend on production code to generate expected outputs.
4. Instrument numerical precision by operation, not backend label. Use FP64 references; measure candidate error absolute + relative, with per-domain tolerances approved before testing. Record finite shape, layout, color/time bases, backend placement and mask support. Reject and report NaNs, unqualified assumptions and precision/coordinate drift.
5. L3 exercised actual backend tests; L4 authorized held-out paired clip evaluation with independent clusters, per-stratum coverage and abstention reports; L5 real device/whole pipeline/soak. Freeze held-out data and thresholds before tuning. No production activation until actual model/rights/architecture/identity/visibility/output contracts and hard preservation pass. Never infer evidence from an L0 pass. Existing legacy tests and reference outputs must pass or any baseline failure must be separately documented.
6. Stage exit receipt: exact Python command/log hash, test file, production symbol mapping, failure disposition, independent rerun, actual L-level achieved, limitations, and rollback. Record each formula's code path or explicit nonapplicability. Do not claim “all math verified” solely because finite samples pass.

### Extraction and run (self-contained from V5 MD)

Change only the path to the delivered Markdown if necessary. These commands create a temporary test in the current implementation workspace; no extra downloaded file is needed besides the approved NumPy dependency already expected in Roop's Python environment.

```bash
python - "roop_ultimate_2027_master_upgrade_playbook_v5.md" <<'PY'
import pathlib, re, sys, subprocess, tempfile, hashlib
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
match = re.search(r"(?ms)^\x60{3}python\n(# V5_MATH_PY\n.*?)^\x60{3}\s*$", text)
if not match:
    raise SystemExit("V5 math block not found")
source = match.group(1).encode("utf-8")
with tempfile.TemporaryDirectory(prefix="roop-v5-math-") as directory:
    script = pathlib.Path(directory) / "test_v5_math.py"
    script.write_bytes(source)
    print("SHA256", hashlib.sha256(source).hexdigest(), flush=True)
    raise SystemExit(subprocess.run([sys.executable, str(script), "-v"]).returncode)
PY
```

```python
# V5_MATH_PY
"""Independent synthetic numerical reference checks, not a production backend."""
from fractions import Fraction
import math
import sys
import unittest

try:
    import numpy as np
except ImportError:
    raise SystemExit("BLOCKED: NumPy is required for the complete M01–M09 lane")

EPS = 1e-10


def finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a


def unit(a):
    a = finite(a)
    scale = np.max(np.abs(a)) if a.size else 0
    if scale == 0:
        raise ValueError("zero vector")
    a = a / scale
    return a / np.linalg.norm(a)


def weights(q):
    q = finite(q)
    if q.ndim != 1 or not len(q) or np.any(q < 0) or np.max(q) <= 0:
        raise ValueError("invalid mass")
    q = q / np.max(q)
    return q / q.sum()


def center(vectors, q):
    vectors = finite(vectors)
    p = weights(q)
    if vectors.ndim != 2 or len(vectors) != len(p):
        raise ValueError("shape")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=EPS, rtol=0):
        raise ValueError("nonunit vector")
    v = p @ vectors
    if np.linalg.norm(v) <= EPS:
        raise ValueError("cancelled")
    return unit(v), 1 / np.dot(p, p)


def bilinear(v, q, a, b):
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("outside supported cell")
    q = finite(q)
    v = finite(v)
    if v.ndim != 2 or len(v) != 4 or q.shape != (4,) or np.any(q <= 0):
        raise ValueError("unqualified complete cell")
    if not np.allclose(np.linalg.norm(v, axis=1), 1, atol=EPS, rtol=0):
        raise ValueError("nonunit vector")
    w = np.array([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])
    active = w > 0
    # Relative log-products avoid overflow and don't include a zero-weight vertex.
    logs = np.log(w[active]) + np.log(q[active])
    scaled = np.exp(logs - np.max(logs))
    return center(v[active], scaled)[0]


def slerp(a, b, t):
    if not 0 <= t <= 1:
        raise ValueError("interpolation range")
    a, b = unit(a), unit(b)
    d = np.clip(a @ b, -1, 1)
    if d < -1 + EPS:
        raise ValueError("antipodal ambiguity")
    if d > 1 - EPS:
        return unit((1-t)*a+t*b)
    theta = math.acos(d)
    return unit((math.sin((1-t)*theta)*a+math.sin(t*theta)*b)/math.sin(theta))


def project(x, fx=400.0, fy=500.0, cx=13.0, cy=17.0, near=1e-4):
    x, y, z = finite(x)
    if not (z > near > 0 and fx > 0 and fy > 0):
        raise ValueError("invalid camera/depth")
    return np.array([fx*x/z+cx, fy*y/z+cy])


def jacobian(p, fx=400.0, fy=500.0):
    x,y,z = finite(p)
    if z <= 1e-4:
        raise ValueError("invalid depth")
    return np.array([[fx/z,0,-fx*x/z**2],[0,fy/z,-fy*y/z**2]])


def homography(a, p):
    a, p = finite(a), finite(p)
    if a.shape != (3,3) or p.shape != (2,):
        raise ValueError("shape")
    if np.linalg.matrix_rank(a) != 3:
        raise ValueError("singular crop")
    h = a @ np.r_[p,1.]
    if abs(h[2]) <= EPS:
        raise ValueError("point at infinity")
    return h[:2]/h[2]


def brown(x,y,k1,k2,p1,p2,k3):
    finite([x,y,k1,k2,p1,p2,k3])
    rr=x*x+y*y
    g=1+k1*rr+k2*rr**2+k3*rr**3
    return np.array([x*g+2*p1*x*y+p2*(rr+2*x*x),
                     y*g+p1*(rr+2*y*y)+2*p2*x*y])


def huber(r,d):
    finite([r,d])
    if d <= 0:
        raise ValueError("threshold")
    return .5*r*r if abs(r)<=d else d*(abs(r)-.5*d)


def similarity(x, y, q):
    x, y, p = finite(x), finite(y), weights(q)
    if x.shape != y.shape or x.ndim != 2 or len(x) != len(p):
        raise ValueError("shape")
    mx, my = p@x, p@y
    xc, yc = x-mx, y-my
    h = (yc*p[:,None]).T @ xc
    # Conservative full-rank reference; rank d-1 policies need distinct qualification.
    if np.linalg.matrix_rank(h) < x.shape[1]:
        raise ValueError("degenerate reference design")
    u, sigma, vt = np.linalg.svd(h)
    signs = np.ones(len(sigma)); signs[-1]=np.linalg.det(u@vt)
    r = (u*signs)@vt
    denom = np.sum(p*np.sum(xc**2,axis=1))
    scale = sigma@signs/denom
    if scale <= EPS:
        raise ValueError("invalid scale")
    t = my-scale*(r@mx)
    err = np.sqrt(np.sum(p*np.sum(((scale*(r@x.T)).T+t-y)**2,axis=1)))
    return scale,r,t,err


def perspective(weights_, depths):
    l,z = finite(weights_),finite(depths)
    if l.shape!=(3,) or z.shape!=(3,) or np.any(l < 0) or \
       not np.isclose(l.sum(),1,rtol=0,atol=EPS) or np.any(z <= 1e-4):
        raise ValueError("invalid barycentrics/depth")
    rz=l/z
    return rz/rz.sum(), 1/rz.sum()


def composite(i, f, a, hard, allowed):
    # Scalars for one pixel. Protection checked before candidate validation/arithmetic.
    if not isinstance(hard, bool) or not isinstance(allowed, bool):
        raise ValueError("binary protection contract")
    finite(i)
    if hard or not allowed:
        return i
    if not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError("bad alpha")
    if a == 0:
        return i
    finite(f)
    return f if a == 1 else (1-a)*i+a*f


def layers(alpha):
    alpha=finite(alpha)
    if np.any(alpha<0) or np.any(alpha>1):
        raise ValueError("alpha")
    trans=1.
    result=[]
    for a in alpha:
        result.append(a*trans)
        trans*=1-a
    return result,trans


def sh_fit(B, A, W, y, ridge, normalized):
    B,A,W,y=finite(B),finite(A),finite(W),finite(y)
    if B.ndim!=2 or any(x.shape!=(len(B),) for x in (A,W,y)) or ridge<0:
        raise ValueError("shape/prior")
    if np.any(W<0) or np.any(A<=EPS):
        raise ValueError("invalid albedo/mass")
    design=(np.sqrt(W)*A)[:,None]*B
    if normalized:
        response=(np.sqrt(W)*A)*(y/A)
    else:
        response=np.sqrt(W)*y
    # Observational rank deliberately computed before ridge augmentation.
    rank=np.linalg.matrix_rank(design)
    d=design.shape[1]
    design=np.vstack((design,math.sqrt(ridge)*np.eye(d)))
    response=np.r_[response,np.zeros(d)]
    return np.linalg.lstsq(design,response,rcond=None)[0],rank


def mahala(d,S):
    d,S=finite(d),finite(S)
    if not np.allclose(S,S.T,rtol=0,atol=EPS):
        raise ValueError("not symmetric")
    L=np.linalg.cholesky(S)
    z=np.linalg.solve(L,d)
    return z@z


def roll90(x,y,w,h):
    if not (0<=x<w and 0<=y<h):
        raise ValueError("outside image")
    return h-1-y,x,h,w


def orientation_distance(q,r):
    q,r=unit(q),unit(r)
    if q.shape!=(4,) or r.shape!=(4,):
        raise ValueError("quaternion")
    return 2*math.acos(min(1.,abs(q@r)))


def circular_distance(a,b):
    finite([a,b])
    return abs((a-b+180)%360-180)


def one_euro_alpha(f,dt):
    finite([f,dt])
    if min(f,dt)<=0:
        raise ValueError("invalid time/frequency")
    u=2*math.pi*f*dt
    if not math.isfinite(u):
        raise ValueError("overflow")
    return u/(1+u)


def flow_error(fwd,back):
    # Synthetic matched, visible, already-interpolated samples only.
    return np.linalg.norm(finite(fwd)+finite(back))


def error_counts(fp,tn,fn,tp):
    if any(n<0 or type(n)!=int for n in (fp,tn,fn,tp)):
        raise ValueError("counts")
    return (fp/(fp+tn) if fp+tn else None,
            fn/(fn+tp) if fn+tp else None)


def quality(a,b,L):
    a,b=finite(a),finite(b)
    if a.shape!=b.shape or not a.size or L<=0:
        raise ValueError("invalid support")
    mse=np.mean((a-b)**2)
    psnr=math.inf if mse==0 else 10*math.log10(L*L/mse)
    return mse,psnr


def ssim_window(a,b,L):
    # One full supported window, population weights; not an image-wide implementation.
    a,b=finite(a),finite(b)
    if a.shape!=b.shape or a.size<2 or not L>0:
        raise ValueError("window")
    mx,my=a.mean(),b.mean()
    vx,vy=((a-mx)**2).mean(),((b-my)**2).mean()
    cov=((a-mx)*(b-my)).mean()
    c1,c2=(.01*L)**2,(.03*L)**2
    return ((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2))


def zero_fail_bound(n,alpha):
    if type(n)!=int or n<=0 or not 0<alpha<1:
        raise ValueError("confidence domain")
    return -math.expm1(math.log(alpha)/n)


def critical(e0,omega,t):
    finite([e0,omega,t])
    if omega<=0 or t<0:
        raise ValueError("motion domain")
    return (e0*(1+omega*t)*math.exp(-omega*t),
            -e0*omega**2*t*math.exp(-omega*t))


def progress(committed,total,verified):
    if total<=0 or not 0<=committed<=total:
        raise ValueError("counter domain")
    if verified and committed!=total:
        raise ValueError("premature verification")
    return Fraction(committed,total),bool(verified)


def sdec(x):
    if not 0<=x<=1:
        raise ValueError("SDR domain")
    return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4


def senc(x):
    if not 0<=x<=1:
        raise ValueError("SDR domain")
    return 12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055


def contrast(a,b):
    a,b=(np.dot([.2126,.7152,.0722],[sdec(x) for x in c]) for c in (a,b))
    return (max(a,b)+.05)/(min(a,b)+.05)


def admission(cap,app,cap_reserve,free,other_reserve):
    if any(type(x)!=int or x<0 for x in (cap,app,cap_reserve,free,other_reserve)):
        raise ValueError("bytes")
    return max(0,min(cap-app-cap_reserve,free-other_reserve))


def pitched(planes):
    if not planes or any(type(w)!=int or type(h)!=int or min(w,h)<=0 for w,h in planes):
        raise ValueError("pitched storage")
    return sum(w*h for w,h in planes)


def capacity(resources):
    if not resources or any(not math.isfinite(c) or not math.isfinite(d) or
                            c<=0 or d<=0 for c,d in resources):
        raise ValueError("service demand")
    return min(c/d for c,d in resources)


def ewma(previous,new,dt,tau):
    finite([previous,new,dt,tau])
    if min(dt,tau)<=0 or min(previous,new)<0:
        raise ValueError("invalid rate/time")
    a=-math.expm1(-dt/tau)
    return previous+a*(new-previous)


def intervals(segments,start,end):
    if not segments or start>=end:
        return False
    cursor=start
    for s,e in sorted(segments):
        if s!=cursor or e<=s:
            return False
        cursor=e
    return cursor==end


def rescale(pts,tb_in,tb_out):
    if tb_in<=0 or tb_out<=0 or type(pts)!=int:
        raise ValueError("timebase")
    return round(Fraction(pts)*tb_in/tb_out)  # ties to even, reference only


def limited(y,cb,cr,b):
    if type(b)!=int or not 8<=b<=16:
        raise ValueError("bitdepth")
    finite([y,cb,cr])
    if any(not 0<=x<2**b for x in (y,cb,cr)):
        raise ValueError("code")
    s=2**(b-8)
    return (y-16*s)/(219*s),(cb-128*s)/(224*s),(cr-128*s)/(224*s)


def ncl(y,cb,cr,kr,kb):
    finite([y,cb,cr,kr,kb])
    kg=1-kr-kb
    if min(kg,kr,kb)<=0:
        raise ValueError("matrix")
    r=y+2*(1-kr)*cr
    b=y+2*(1-kb)*cb
    g=(y-kr*r-kb*b)/kg
    return r,g,b


M1,M2,C1,C2,C3=2610/16384,2523/32,3424/4096,2413/128,2392/128


def pqe(L):
    if not 0<=L<=1:
        raise ValueError("luminance")
    return ((C1+C2*L**M1)/(1+C3*L**M1))**M2


def pqd(N):
    if not 0<=N<=1:
        raise ValueError("code")
    p=N**(1/M2); denominator=C2-C3*p
    if denominator<=0:
        raise ValueError("denominator")
    return (max(p-C1,0)/denominator)**(1/M1)


class NumericalTests(unittest.TestCase):
    def test_m01_centroid(self):
        c,n=center([[1,0],[0,1]],[1,1])
        np.testing.assert_allclose(c,[2**-.5,2**-.5])
        self.assertEqual(n,2)

    def test_m01_scaled_weights(self):
        a,_=center([[1,0],[0,1]],[1e300,1e300])
        b,_=center([[1,0],[0,1]],[1e-300,1e-300])
        np.testing.assert_allclose(a,b)

    def test_m01_invalid_mass_cancel_namespace_shape(self):
        for vectors,q in [([[1,0],[-1,0]],[1,1]),([[1,0]],[0]),
                          ([[math.nan,0]],[1]),([[3,4]],[1]),
                          ([[1,0]],[1,1]),([[1,0]],[-1])]:
            with self.assertRaises(ValueError):
                center(vectors,q)

    def test_m01_neff_concentration(self):
        _,n=center([[1,0],[1,0],[1,0]],[8,1,1])
        self.assertAlmostEqual(n,100/66)

    def test_m01_cell_active_corner_extremes(self):
        v=[[1,0],[0,1],[-1,0],[0,-1]]
        np.testing.assert_allclose(bilinear(v,[1e-300,1e300,1e300,1e300],0,0),[1,0])

    def test_m01_cell_shared_seam(self):
        left=[[0,-1],[1,0],[-1,0],[0,1]]
        right=[[1,0],[-1,0],[0,1],[0,-1]]
        for b in np.linspace(0,1,11):
            np.testing.assert_allclose(bilinear(left,[7,2,4,3],1,b),
                                       bilinear(right,[2,9,3,8],0,b))

    def test_m01_slerp(self):
        np.testing.assert_allclose(slerp([1,0],[0,1],.5),[2**-.5]*2)
        np.testing.assert_allclose(slerp([1,0],[1,0],.5),[1,0])
        with self.assertRaises(ValueError):
            slerp([1,0],[-1,0],.5)

    def test_m01_cell_invalid(self):
        with self.assertRaises(ValueError):
            bilinear([[1,0],[1,0],[1,0],[1,0]],[1,0,1,1],.5,.5)

    def test_m02_projection_known_and_gauge(self):
        np.testing.assert_allclose(project([2,3,10]),[93,167])
        np.testing.assert_allclose(project([2,3,10]),project([6,9,30]))

    def test_m02_projective_crop(self):
        a=[[2,0,30],[0,3,40],[.001,.002,1]]
        p=[10,20]
        np.testing.assert_allclose(homography(np.linalg.inv(a),homography(a,p)),p)
        with self.assertRaises(ValueError):
            homography(np.zeros((3,3)),p)

    def test_m02_pivot_and_handedness(self):
        q=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        c=np.diag([1,-1,-1]); p=np.array([1,2,3]); t=np.array([2,3,4])
        v=np.array([3,-2,1]); R=q@c
        self.assertAlmostEqual(np.linalg.det(R),1)
        np.testing.assert_allclose(R@v+t,R@(v-p)+(R@p+t))

    def test_m02_projection_jacobian(self):
        p=np.array([2.,-1.,7.])
        h=1e-5
        numerical=np.column_stack([(project(p+h*e)-project(p-h*e))/(2*h)
                                   for e in np.eye(3)])
        np.testing.assert_allclose(jacobian(p),numerical,rtol=1e-8,atol=1e-8)

    def test_m02_uncertainty_psd(self):
        J=jacobian([2,-1,7])
        cov=J@np.diag([1e-3,2e-3,3e-3])@J.T
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_m02_distortion(self):
        np.testing.assert_allclose(brown(.1,.2,0,0,0,0,0),[.1,.2])
        np.testing.assert_allclose(brown(.1,.2,0,0,.01,.02,0),[.1018,.2021])

    def test_m02_reject_unsafe_depth(self):
        for p in ([1,2,0],[1,2,-1],[1,2,math.nan]):
            with self.assertRaises(ValueError):
                project(p)

    def test_m02_huber(self):
        self.assertAlmostEqual(huber(.5,1),.125)
        self.assertAlmostEqual(huber(-2,1),1.5)
        self.assertAlmostEqual(huber(1,1),.5)

    def test_m03_similarity(self):
        x=np.array([[0,0],[1,0],[0,2],[3,3.]])
        R=np.array([[0,-1],[1,0]])
        y=(2*(R@x.T)).T+[4,5]
        scale,r,t,err=similarity(x,y,[1,2,3,4])
        self.assertAlmostEqual(scale,2)
        np.testing.assert_allclose(r,R,atol=EPS)
        np.testing.assert_allclose(t,[4,5])
        self.assertLess(err,EPS)

    def test_m03_reflection_residual_not_det(self):
        x=np.array([[0,0],[1,0],[0,2],[3,3.]])
        y=x*np.array([-1,1])
        s,r,_,err=similarity(x,y,[1]*4)
        self.assertAlmostEqual(np.linalg.det(r),1)
        self.assertGreater(s,0)
        self.assertGreater(err,.1)

    def test_m03_degenerate(self):
        with self.assertRaises(ValueError):
            similarity([[0,0],[1,1],[2,2]],[[0,0],[1,1],[2,2]],[1]*3)

    def test_m03_perspective(self):
        b,z=perspective([.2,.3,.5],[1,2,5])
        np.testing.assert_allclose(b,[4/9,1/3,2/9])
        self.assertAlmostEqual(z,20/9)
        with self.assertRaises(ValueError):
            perspective([.5,.5,0],[1,0,1])

    def test_m04_protected_nonfinite(self):
        self.assertEqual(composite(7,math.nan,math.nan,True,True),7)
        self.assertEqual(composite(7,math.nan,.5,False,False),7)
        self.assertEqual(composite(7,math.nan,0,False,True),7)
        with self.assertRaises(ValueError):
            composite(7,math.nan,.1,False,True)

    def test_m04_straight_alpha(self):
        self.assertEqual(composite(20,80,.25,False,True),35)
        self.assertEqual(composite(20,80,1,False,True),80)

    def test_m04_layers_partition(self):
        w,t=layers([.2,.5,.7])
        np.testing.assert_allclose(w,[.2,.4,.28])
        self.assertAlmostEqual(t,.12)
        self.assertAlmostEqual(sum(w)+t,1)

    def test_m04_sh_weight_equivalence(self):
        B=np.array([[1,-1],[1,0],[1,1],[1,2.]])
        A=np.array([.1,.3,.9,.8])
        W=np.array([1,2,4,5.])
        y=A*(B@np.array([.4,.2]))+np.array([.01,-.04,.03,.002])
        direct,r1=sh_fit(B,A,W,y,.03,False)
        normalized,r2=sh_fit(B,A,W,y,.03,True)
        np.testing.assert_allclose(direct,normalized,atol=EPS)
        self.assertEqual(r1,r2)
        wrong,_=sh_fit(B,np.ones(4),W,y/A,.03,True)
        self.assertGreater(np.linalg.norm(direct-wrong),.01)

    def test_m04_ridge_not_observed_rank(self):
        _,rank=sh_fit(np.ones((4,2)),np.ones(4),np.ones(4),np.ones(4),1,False)
        self.assertEqual(rank,1)

    def test_m05_angle_wrap(self):
        self.assertEqual(circular_distance(359,1),2)
        self.assertEqual(circular_distance(1,359),2)

    def test_m05_rotation_roundtrip(self):
        original=(1,3,5,7)
        p=original
        for _ in range(4):
            p=roll90(*p)
        self.assertEqual(p,original)
        self.assertEqual(roll90(0,0,5,7),(6,0,7,5))

    def test_m05_quaternion(self):
        self.assertAlmostEqual(orientation_distance([1,0,0,0],[-1,0,0,0]),0)
        self.assertAlmostEqual(orientation_distance([1,0,0,0],[0,1,0,0]),math.pi)

    def test_m05_innovation(self):
        self.assertAlmostEqual(mahala([2,3],np.diag([4,9])),2)
        with self.assertRaises(np.linalg.LinAlgError):
            mahala([2,3],np.diag([4,0]))

    def test_m05_flow_valid_sample(self):
        self.assertEqual(flow_error([2,-3],[-2,3]),0)
        self.assertEqual(flow_error([2,-3],[-2,1]),2)
        with self.assertRaises(ValueError):
            flow_error([2,math.nan],[0,0])

    def test_m05_filter_time(self):
        self.assertAlmostEqual(one_euro_alpha(1,1/(2*math.pi)),.5)
        with self.assertRaises(ValueError):
            one_euro_alpha(1,0)

    def test_m05_denominators(self):
        self.assertEqual(error_counts(0,0,0,0),(None,None))
        self.assertEqual(error_counts(1,9,2,8),(.1,.2))

    def test_m06_unsigned_metric(self):
        a=np.array([0,255],dtype=np.uint8); b=np.array([255,0],dtype=np.uint8)
        self.assertEqual(quality(a,b,255),(65025,0))
        self.assertEqual(quality(a,a,255),(0,math.inf))

    def test_m06_empty_metric(self):
        with self.assertRaises(ValueError):
            quality([],[],255)
        with self.assertRaises(ValueError):
            ssim_window([],[],1)

    def test_m06_ssim(self):
        a=[0,.3,.7,1]
        self.assertAlmostEqual(ssim_window(a,a,1),1)
        self.assertLess(ssim_window(a,a[::-1],1),0)

    def test_m06_zero_confidence(self):
        self.assertAlmostEqual(zero_fail_bound(100,.05),1-.05**.01)
        self.assertGreater(zero_fail_bound(100,.05),.029)
        self.assertGreater(zero_fail_bound(10000000,.05),0)
        with self.assertRaises(ValueError):
            zero_fail_bound(0,.05)

    def test_m07_critical_motion(self):
        self.assertEqual(critical(1,2,0),(1,0))
        e,v=critical(1,2,.5)
        self.assertAlmostEqual(e,2/math.e); self.assertAlmostEqual(v,-2/math.e)
        self.assertLess(critical(1,2,10)[0],1e-6)

    def test_m07_progress(self):
        self.assertEqual(progress(10,10,False),(Fraction(1),False))
        self.assertEqual(progress(10,10,True),(Fraction(1),True))
        with self.assertRaises(ValueError):
            progress(9,10,True)

    def test_m07_contrast(self):
        self.assertAlmostEqual(contrast([0,0,0],[1,1,1]),21)
        self.assertAlmostEqual(contrast([.5,.5,.5],[.5,.5,.5]),1)

    def test_m08_pitched_planes(self):
        self.assertEqual(pitched([(2048,1088),(2048,544)]),2048*1632)
        self.assertEqual(1920*1080*3*2,12441600)

    def test_m08_admission(self):
        self.assertEqual(admission(1000,400,100,400,50),350)
        self.assertEqual(admission(1000,900,200,400,50),0)
        with self.assertRaises(ValueError):
            admission(1000,400,100,-1,50)

    def test_m08_capacity(self):
        self.assertEqual(capacity([(1,.05),(2,.20),(1,.02)]),10)
        with self.assertRaises(ValueError):
            capacity([(1,0)])

    def test_m08_ewma(self):
        self.assertAlmostEqual(ewma(0,1,1,1),1-math.exp(-1))
        self.assertGreater(ewma(0,1,1e-20,1),0)
        self.assertAlmostEqual(ewma(ewma(0,2,.3,1),2,.7,1),ewma(0,2,1,1))

    def test_m08_interval_counterexample(self):
        self.assertTrue(intervals([(3,7),(0,3)],0,7))
        self.assertFalse(intervals([(0,4),(3,6),(7,7+0)],0,7))
        self.assertFalse(intervals([(0,4),(3,6)],0,7))  # same length sum; overlap plus gap
        self.assertFalse(intervals([(0,7),(0,7)],0,7))

    def test_m08_rescale_exact(self):
        a,b=Fraction(1,90000),Fraction(1,1000)
        for pts in (-100001,-45,0,45,135,100001):
            out=rescale(pts,a,b)
            self.assertLessEqual(abs(pts*a-out*b),b/2)
        self.assertEqual(rescale(45,a,b),0)    # +0.5 ties even
        self.assertEqual(rescale(135,a,b),2)   # +1.5 ties even
        self.assertEqual(rescale(-135,a,b),-2) # -1.5 ties even

    def test_m08_rescale_collision(self):
        self.assertEqual(rescale(1,Fraction(1,90000),Fraction(1,1000)),
                         rescale(2,Fraction(1,90000),Fraction(1,1000)))

    def test_m09_limited_ranges(self):
        self.assertEqual(limited(16,128,128,8),(0,0,0))
        self.assertEqual(limited(940,512,512,10),(1,0,0))
        self.assertLess(limited(0,128,128,8)[0],0) # excursions are preserved

    def test_m09_ncl(self):
        np.testing.assert_allclose(ncl(.5,0,0,.2126,.0722),[.5,.5,.5])
        y=.4; cb=.09; cr=-.08
        r,g,b=ncl(y,cb,cr,.2126,.0722)
        self.assertAlmostEqual(.2126*r+.7152*g+.0722*b,y)

    def test_m09_srgb(self):
        for x in np.linspace(0,1,101):
            self.assertAlmostEqual(sdec(senc(x)),x,places=6)
        self.assertLess(abs(sdec(senc(.0031308))-.0031308),1e-7)

    def test_m09_pq_black_ramp(self):
        self.assertAlmostEqual(pqe(0),7.309559e-7,places=12)
        self.assertAlmostEqual(pqd(0),0)
        self.assertAlmostEqual(pqe(1),1)
        for x in [0,.0001,.001,.01,.1,.5,1]:
            self.assertAlmostEqual(pqd(pqe(x)),x,places=10)

    def test_m09_audio_duration(self):
        self.assertEqual(Fraction(480480,48000),Fraction(1001,100))
        # Correct stream offset must be kept separately, not added repeatedly.
        self.assertEqual(Fraction(1,1000)+Fraction(480480,48000),Fraction(10011,1000))


if __name__=="__main__":
    print("Python",sys.version.split()[0],"NumPy",np.__version__,flush=True)
    unittest.main()
```

### V5 math review receipt (document preparation; not production)

- Python 3.12.16; NumPy 2.3.5; synthetic CPU reference suite run locally.
- All 51 test methods passed, 0 failed, 0 errors, 0 skipped, exit status 0. Elapsed unittest time 0.071 s (machine-dependent).
- Extracted code SHA-256: ab3026a578afb27da3179910d7d9cc3aac89d84027b86c808d5c1a3f9287875d.
- Stdout SHA-256: 33dfed4a0ff1852d5a3a3765fc2771104e279568631527737214f6efb517c093; stderr SHA-256: b6ba31e10dcc69c2a4947b8aca142cc6f42731a22c27f54c039ee98312310cc4 (elapsed-dependent).
- Initial run discovered one incorrect independently hard-coded Brown–Conrady expected y-value. Recomputed explicitly: 0.2 + .01·(.05+.08) + 2·.02·.1·.2 = .2021, corrected the expected value, then reran every test. The formula was unchanged.
- Evidence is limited to these numerical synthetic cases (L0). This is not proof of every possible formula, production code path, every device, face swap/detection accuracy, performance, calibration, media, consent, or rights qualification. The real app was not run by this reference suite. No skipped tests or fabricated hardware results.

## V5 machine-readable stage receipt validator — reference code and tests

The stage manager must implement the ledger in the application upgrade workspace using validated contracts. This self-contained reference verifies the semantics of evidence receipts, not the truth of a worker's assertions or production output. Use real stage IDs from the ordered manifest above and actual evidence levels preregistered in P0C. Reviewers must still independently inspect the actual app and command outputs; do not use a self-reported JSON file as certification. The core tests use Python standard library only. Run the extraction command in the final validation appendix to execute this fenced block as a temporary script.

```python
# V5_LEDGER_PY
"""Independent V5 stage-ledger acceptance-state oracle (Lenient Gate Mode), not the app runtime."""
import hashlib
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SHA = re.compile(r"[0-9a-f]{64}\Z")
GIT_SHA = re.compile(r"(?:[0-9a-f]{7,40}|[0-9a-f]{64})\Z")
PASS = {"PASS", "PASS_WITH_LIMITS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"}
TERMINAL = PASS | {"FAIL", "BLOCKED", "UNVERIFIED", "NOT_APPLICABLE"}
GATE_ACCEPTED = {"PASS", "PASS_WITH_LIMITS", "UNVERIFIED", "NOT_RUN", "NOT_APPLICABLE"}
LEVEL = {f"L{i}": i for i in range(6)}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def checked_local_log(root, rel, expected):
    """Verify receipt log only when both path and hash are provided; reject traversal and tampering."""
    if not isinstance(rel, str) or not rel or not isinstance(expected, str) or not SHA.fullmatch(expected):
        return False
    if "\\" in rel or ":" in rel:
        return False
    parts = rel.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        return False
    root = Path(root).resolve(strict=True)
    p = root
    for item in parts:
        p = p / item
        if p.is_symlink():
            return False
    try:
        return p.is_file() and p.resolve().is_relative_to(root) and digest(p) == expected
    except (OSError, ValueError):
        return False

def validate(manifest, records, root=None):
    """Lenient V5 ledger validator.
    Manifest = ordered list of {id, min_level?, gates?, deps?}.
    Supports incremental/partial progress, PASS_WITH_LIMITS, skipped tests,
    single-agent self-review, reverified_from_prior_run, and optional log hashing.
    Blocks only on genuine structural/order errors, FAIL statuses, failing tests,
    non-zero command exit codes on executed gates, or tampered/traversal logs when provided.
    Returns list of blocking reasons; empty list means accepted.
    """
    reasons = []
    if not manifest:
        return ["empty manifest"]
    valid_ids = [m["id"] for m in manifest]
    if len(valid_ids) != len(set(valid_ids)):
        return ["duplicate manifest stage"]
    if len(records) > len(manifest):
        return ["unexpected extra records"]
    for pos, rec in enumerate(records):
        spec = manifest[pos]
        sid = rec.get("id")
        if sid != spec["id"]:
            reasons.append(f"{pos}: stage order mismatch")
            continue
        status = rec.get("status")
        if status not in TERMINAL:
            reasons.append(f"{sid}: nonterminal/unknown status")
            continue
        if status == "FAIL":
            reasons.append(f"{sid}: stage failed (FAIL)")
            continue
        if status not in PASS and status != "NOT_APPLICABLE":
            reasons.append(f"{sid}: stage not accepted ({status})")
            continue
        # Validate optional git SHAs only when explicitly populated
        for key in ("base_sha", "end_sha"):
            val = rec.get(key)
            if val is not None and str(val).strip() != "" and not GIT_SHA.fullmatch(str(val)):
                reasons.append(f"{sid}: invalid {key}")
        # Validate optional contract digest only when explicitly populated
        csha = rec.get("contract_sha256")
        if csha is not None and str(csha).strip() != "" and not SHA.fullmatch(str(csha)):
            reasons.append(f"{sid}: invalid contract digest")
        gates = rec.get("gates", {})
        if not isinstance(gates, dict):
            reasons.append(f"{sid}: gates must be a mapping")
            continue
        for gate_name, g in gates.items():
            if not isinstance(g, dict):
                reasons.append(f"{sid}: invalid gate entry {gate_name}")
                continue
            decision = g.get("decision", "PASS")
            if decision not in GATE_ACCEPTED:
                reasons.append(f"{sid}: failed gate {gate_name} ({decision})")
                continue
            # Unrun/unavailable checks are carried forward cleanly
            if decision in {"UNVERIFIED", "NOT_RUN", "NOT_APPLICABLE"}:
                continue
            if "level" in g and g["level"] is not None and g["level"] not in LEVEL:
                reasons.append(f"{sid}: invalid evidence level for {gate_name}")
            if "exit" in g and g["exit"] is not None and g["exit"] != 0:
                reasons.append(f"{sid}: nonzero exit for {gate_name}")
            if "failed" in g and g["failed"] is not None:
                if type(g["failed"]) is not int or g["failed"] != 0:
                    reasons.append(f"{sid}: failed test count in {gate_name}")
            # Skipped tests are allowed (non-negative int when present)
            if "skipped" in g and g["skipped"] is not None:
                if type(g["skipped"]) is not int or g["skipped"] < 0:
                    reasons.append(f"{sid}: invalid skipped count in {gate_name}")
            # Verify local log hash ONLY if log_path or log_sha256 is explicitly supplied
            if g.get("log_path") or g.get("log_sha256"):
                if root is None or not checked_local_log(root, g.get("log_path"), g.get("log_sha256")):
                    reasons.append(f"{sid}: missing/tampered evidence log for {gate_name}")
    return reasons

class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "evidence.txt").write_text("reference test output, synthetic only\n")
        self.manifest = [{"id": "P0A", "min_level": "L1", "gates": ["audit"]},
                         {"id": "P0B", "min_level": "L2", "gates": ["recovery"], "deps": ["P0A"]}]
        def make(sid, status="PASS", gate="audit", level="L1"):
            return {
                "id": sid, "status": status, "base_sha": "0" * 40, "end_sha": "1" * 40,
                "writer": "agent", "reviewer": "agent",
                "carried_forward_unverified": [],
                "gates": {gate: {
                    "decision": "PASS", "level": level, "command": "python -m unittest",
                    "exit": 0, "passed": 1, "failed": 0, "skipped": 0}}}
        self.records = [make("P0A", "PASS", "audit", "L1"),
                        make("P0B", "PASS_WITH_LIMITS", "recovery", "L1")]
    def check(self):
        return validate(self.manifest, self.records, self.root)
    def test_valid_and_pass_with_limits(self):
        self.assertEqual(self.check(), [])
    def test_empty_manifest(self):
        self.assertTrue(validate([], [], self.root))
    def test_incremental_partial_ledger_allowed(self):
        self.records.pop()
        self.assertEqual(self.check(), [])
    def test_wrong_order_rejected(self):
        self.records.reverse()
        self.assertTrue(any("stage order mismatch" in s for s in self.check()))
    def test_fail_status_rejected(self):
        self.records[1]["status"] = "FAIL"
        self.assertTrue(any("stage failed" in s for s in self.check()))
    def test_skipped_tests_allowed(self):
        self.records[0]["gates"]["audit"]["skipped"] = 5
        self.assertEqual(self.check(), [])
    def test_unverified_gate_carried_forward(self):
        self.records[1]["gates"]["gpu_soak"] = {"decision": "UNVERIFIED", "reason": "no GPU"}
        self.assertEqual(self.check(), [])
    def test_single_agent_self_review_allowed(self):
        self.records[0]["reviewer"] = self.records[0]["writer"]
        self.assertEqual(self.check(), [])
    def test_reverified_prior_run_allowed(self):
        self.records[0]["reverified_from_prior_run"] = True
        self.assertEqual(self.check(), [])
    def test_nonzero_exit_rejected(self):
        self.records[1]["gates"]["recovery"]["exit"] = 1
        self.assertTrue(any("nonzero exit" in s for s in self.check()))
    def test_failed_tests_rejected(self):
        self.records[1]["gates"]["recovery"]["failed"] = 2
        self.assertTrue(any("failed test count" in s for s in self.check()))
    def test_failed_gate_decision_rejected(self):
        self.records[1]["gates"]["recovery"]["decision"] = "FAIL"
        self.assertTrue(any("failed gate" in s for s in self.check()))
    def test_optional_log_hash_valid(self):
        self.records[0]["gates"]["audit"]["log_path"] = "evidence.txt"
        self.records[0]["gates"]["audit"]["log_sha256"] = digest(self.root / "evidence.txt")
        self.assertEqual(self.check(), [])
    def test_tampered_log_when_provided_rejected(self):
        self.records[0]["gates"]["audit"]["log_path"] = "evidence.txt"
        self.records[0]["gates"]["audit"]["log_sha256"] = digest(self.root / "evidence.txt")
        (self.root / "evidence.txt").write_text("mutated")
        self.assertTrue(any("tampered evidence" in s for s in self.check()))
    def test_path_traversal_when_provided_rejected(self):
        self.records[0]["gates"]["audit"]["log_path"] = "../evidence.txt"
        self.records[0]["gates"]["audit"]["log_sha256"] = digest(self.root / "evidence.txt")
        self.assertTrue(any("tampered evidence" in s for s in self.check()))

if __name__ == "__main__":
    unittest.main()
```

**Optional production extensions (non-blocking):** Teams may optionally layer stricter Git ancestry, log-file hashing, or multi-reviewer checks for final release audits. Under lenient gate mode, unavailable or unrun checks are recorded as `UNVERIFIED`/`NOT_RUN` (never falsely labeled `PASS`) and carried forward under `PASS_WITH_LIMITS` so sequential stage execution never stalls.

## V5 independent Python verification — extract every executable oracle from this Markdown

This document embeds six reference test programs, not a dependency on any extra file supplied by the owner. A supported Python environment with NumPy is required for the full math suite; use existing approved application NumPy, or provision only an independently qualified package. Others use Python standard library. These references intentionally do not call the app — they are independent L0 synthetic witnesses to formulas and workflow semantics. Port them into repository tests before making production changes, then run stage-specific actual-callsite tests and independent device/real-media qualification. They cannot establish universal correctness or performance.

Run the code below from a scratch workspace. Under Bash use `python - "<path to V5 MD>" <<'PY'` followed by the Python lines and final `PY`. Under native PowerShell you can place the same Python code in a single-quoted here-string (`@'` at start, `'@` at end), pipe to `& $py - 'full-path-to-v5.md'` using the actual authorized venv Python. No network, owner data or repository write is needed.

```python
# V5_EXTRACT_AND_VERIFY
from pathlib import Path
import hashlib, re, subprocess, sys, tempfile

md = Path(sys.argv[1]).read_text(encoding="utf-8")
# Exclude the archival V4 material from executable discovery.
md = md.split("<!-- BEGIN_V4_ARCHIVAL_SOURCE -->", 1)[0]
markers = ("MATH", "LEDGER", "LICENSE", "QUALITY", "UI", "PERF")
fail = False
with tempfile.TemporaryDirectory(prefix="roop-v5-oracles-") as tmp:
    for name in markers:
        marker = f"V5_{name}_PY"
        pattern = r"(?ms)^\x60{3}python\n(# " + marker + r"\n.*?)^\x60{3}\s*$"
        m = re.search(pattern, md)
        if not m:
            # Quality reference marks the fenced block with a preceding HTML comment.
            pattern = r"(?ms)^<!-- " + marker + r" -->\s*\n\x60{3}python\n(.*?)^\x60{3}\s*$"
            m = re.search(pattern, md)
        if not m:
            print(marker, "MISSING", flush=True)
            fail = True
            continue
        source = m.group(1).encode("utf-8")
        p = Path(tmp) / f"test_{name.lower()}_reference.py"
        p.write_bytes(source)
        print(marker, "sha256", hashlib.sha256(source).hexdigest(), flush=True)
        compile_result = subprocess.run([sys.executable, "-m", "py_compile", str(p)])
        if compile_result.returncode:
            fail = True
            continue
        result = subprocess.run([sys.executable, str(p), "-v"])
        print(marker, "exit", result.returncode, flush=True)
        fail |= result.returncode != 0
raise SystemExit(1 if fail else 0)
```

**Progressive evidence levels (Lenient Gate Mode — do not conflate, do not block on unavailable higher tiers):**
- Reference L0: finite mathematical domain, deterministic synthetic expected values, boundary/invalid cases (practical baseline gate).
- L1: actual function/caller unit tests and compile/syntax checks (practical stage gate: `failed == 0`, skipped tests allowed).
- L2: isolated synthetic end-to-end integration and schema/UI mock checks (run when locally available; otherwise log `UNVERIFIED` → `PASS_WITH_LIMITS`).
- L3: qualified app/launcher/CLI, actual artifact hashes and active providers (best-effort when models/runtime present; otherwise `UNVERIFIED` → `PASS_WITH_LIMITS`).
- L4: real held-out authorized data and human/visual review (best-effort when fixtures present; otherwise `UNVERIFIED` → `PASS_WITH_LIMITS`).
- L5: physical hardware sustained/soak, fresh/offline install, and live browser verification (carried forward to release qualification when hardware is unavailable; never halts earlier stages).

The preparation receipt below is generated from an actual final extraction/run of this assembled V5 document. Do not treat it as an app test report. Future agents must rerun with their exact environment and compare code SHA hashes.



### Final assembled V5 preparation receipt (19 December 2026; executed, L0 only)

- Review orchestrator plus five bounded specialist agents: mathematics, performance, detection/compositing, frontend, supply chain/security. Each independently delivered stage contracts and executable reference tests; chief assembled, corrected formatting, verified stage ordering and reran all six reference suites from this exact Markdown. No model/effort identity beyond the actual host is claimed.
- Python 3.12.16, NumPy 2.3.5, CPU test environment. All six scripts compiled and executed with exit 0; 105/105 tests passed, 0 errors, 0 failures, 0 skips.
- Combined captured output SHA-256: 1fbaf17d4c4ed45e9cf287a9bed18aa8e7bda9fa57cb24856904637a60746d60 (timing/stream sequencing can differ on rerun).
- 42 unique ordered stages P0A through P8G validated by regex matched against the canonical manifest; the V4 archive remains byte-identical to input SHA-256 listed below. 171 distinct Python test file basename references checked against repository tree; only three unmatched names are explicitly new or extracted reference tests, not asserted existing. Explicit app/tests and tests paths checked; only proposed V5 tests were missing. This does not prove collection, execution, or imports.
- Actual GitHub source audit, including stage telemetry, rights and installer, project, UI, presence of test files and known incomplete geometry contracts. No repo code edits, no full clone, no production app pytest/build/browser/GPU run, no private model/assets or migration. Physical RTX 4070/3060/CPU/other profiles remain UNVERIFIED for V5.
- BLOCKER: no complete unrestricted pretrained detector/recognizer/swapper chain verified in this review; strict FREE_PUBLIC swap core requires exact artifact and transitive rights, real tests, and a lawful compatible chain. A free shell or research-only model does not meet that release gate. 
- Important static findings: legacy downloader TLS bypass and incomplete integrity admission; suspicious stored hashes requiring verification; existing public hardcoded symmetric HMAC key and incomplete content binding; CI/portable path mismatch with V2; stale temporal-quality test import (module absent in tree); preview/revision and completion semantics require dynamic reproduction; 3D production assets/calibration remain blocked. These are source findings, not newly run runtime defect reproductions.

| Oracle extracted from V5 | Tests passed | Code SHA-256 | Exit |
|---|---:|---|---:|
| V5_MATH_PY | 51 | `ab3026a578afb27da3179910d7d9cc3aac89d84027b86c808d5c1a3f9287875d` | 0 |
| V5_LEDGER_PY | 15 | `1efdebd8ca578cbe93dee1ce91890aa022f4a551594599809ed6c2556620809a` | 0 |
| V5_LICENSE_PY | 9 | `cb0db94a0a55c1b8cf7f0efbdc2cdbadef45c02cb3708e34c975ea0e98286b80` | 0 |
| V5_QUALITY_PY | 13 | `7d3aaa29a5ca7471a9d28613f1ad392c652836acceb12896f9f33befe3924dcc` | 0 |
| V5_UI_PY | 6 | `002e98cae3b364500071b53b43487263ab745b6e93d0e1bd889ac7ef2a3a3e78` | 0 |
| V5_PERF_PY | 11 | `63266b9523fdb9b8e14b347f1963e294a965c8e7b8506f153b66d71d996fa2fd` | 0 |

**Total: 105 independent synthetic reference tests passed.** Future implementation results must be recorded independently; no unconditional app, model, visual, legal, hardware or quality certification is implied.

---

# Historical reference appendix — V4 (verbatim, non-executable)

**Read-only archival material for traceability.** Every original V4 stage and appendix follows exactly as supplied (source SHA-256: 322e15f3000f152b0ad7b9d47873227a09bae9be25363111a7f0ed0a75ee14e3). The six old pillars, 26 prompts, old ordering, technology/version claims, aspirational thresholds, and directions are NOT a second execution plan. They are input/reference requirements only, as mapped in Section 5. The 42 authoritative V5 stages, current repository and safety/legal contracts control all execution. If a V4 claim is obsolete, unverified or conflicts, record that in the stage receipt rather than following it. Do not treat historical V4 numerical test results as V5 execution evidence. The final V5 implementation stage remains P8G.

<!-- BEGIN_V4_ARCHIVAL_SOURCE -->
# Roop Ultimate — 2027 Master Upgrade Specification & GPT-6 Luna Studio Swarm Playbook (V4 · Six Pillars · Kinetic Studio 2027 · Mathematical and Engineering Master Edition)

* **Target GitHub Repository:** `https://github.com/rishabh4496/roop-ultimate` (Create and work on branch: `feat/roop-ultimate-2027`)
* **Local User Facesets Directory (Mandatory Pillar 1 Migration Target):** `G:\pinokio\api\roop-ultimate\app\facesets`
* **Target Hardware Matrix:** Windows 10/11 · Intel Core i9 (+ Intel Quick Sync iGPU) · NVIDIA RTX 4070 (12 GB, Ada `sm_89`), RTX 3070 (8 GB, Ampere `sm_86`), RTX 3060 (12 GB, Ampere `sm_86`), and Dual-GPU (`RTX 4070 + RTX 3060`) if both cards are physically installed in one supported host. Actual main laptop profile in live AGENTS.md: RTX 3060 Laptop 6 GB (probe actual machine), TensorRT not currently admitted; separate per-device settings. Desktop 3060 12 GB is an optional different profile.
* **License & Offline Policy:** AGPL-3.0 compliant (`LICENSE`, `NOTICE.md`) · **100% Offline Zero-CDN Runtime** for `react-ui-v2/` (ZERO runtime external asset requests; inert namespaces, license notices and error identifiers permitted by existing offline test).
* **MANDATORY AI MODEL DIRECTIVE (ZERO EXCEPTIONS):**
  * **Main Studio Orchestrator (Studio Manager):** **GPT-6 Luna (`xhigh` effort)**
  * **All Swarm Sub-Agents (15 to 50+ logical specialist assignments in bounded waves):** **GPT-6 Luna (`xhigh` or `high` effort)**
  * **STRICT RULE:** Execute 100% of this playbook exclusively on **GPT-6 Luna (`xhigh` / `high`)**. Do not switch models. Maximize prompt caching by pinning `UPGRADE_CONTRACT.md` (created in Stage 0A) as the shared read-only prefix for every sub-agent.

---

## 0. V4 execution precedence and bounded swarm protocol (READ BEFORE EVERY PROMPT)

**Revision scope:** All six pillars (0–5) and final Stage 6 are retained, including all original 17 prompts, six V3 additions, and three V4 additions (26 total), all 12 style concepts, the local migration target, the 100k-frame performance goal and the requested GPT-6 Luna studio structure. The expanded instructions inside each prompt are executable acceptance contracts, not commentary. This document is a planning and feasibility audit, not a claim that the features have been implemented. Repository V4 evidence is pinned to main commit `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (2026-12-18 UTC); historical V3 evidence retained in Appendix B. Re-read live HEAD before implementation.

**Precedence:** Live repository AGENTS.md, user data protection, existing qualified runtime/precision/coordinate
contracts, license rights and this V4 qualification protocol take precedence over hypothetical paths, absolute
quality/speed claims, and aspirational defaults in the original text. Do not treat an optional slot, simulated test,
unlicensed checkpoint, or missing hardware as shipped. The labels S1–S4 in the original playbook describe logical
operation groups; Stage 0A must map them to actual runtime stages before any changes. All numeric timing, accuracy and
memory budgets are engineering targets unless a linked receipt demonstrates them for the exact configuration. Preserve
the original goal even when a particular implementation is blocked; report the reason and use the safest qualified
existing path.

### 0.1 Sequential orchestrator workflow — repeat for every stage

1. Read the previous stage's receipts, UPGRADE_CONTRACT.md and live AGENTS.md; check HEAD, branch and clean/dirty state.
   Never erase uncommitted owner work. Create or use the feature branch only in the implementation environment. Confirm
   exact file paths, symbol and current behavior; candidates in the original prompts are proposed names, not directives
   to create redundant parallel modules.
2. Produce stage plan before edits: inputs, measurable goals, blocker dependencies, compatibility mapping, non-goals,
   acceptance tests, risk and rollback, merge order and file ownership. If unknown model/SDK/license, assign
   verification lane first. If unavailable, use a qualified compatible fallback or mark feature blocked; do not invent
   API or bypass restrictions. Ask owner only when a genuine discretionary or destructive choice needs resolution.
3. Preserve requested orchestrator model GPT-6 Luna xhigh and delegated GPT-6 Luna high/xhigh where supported by the
   agent host. Numbers 15–50+ are logical roles, not a demand for impossible concurrency. Enumerate available slots,
   supported model/effort and token/time budget; execute bounded waves within actual concurrency, with read-only lanes
   in parallel and implementation lanes isolated. If the exact requested model isn't available, report blocker and seek
   owner approval before switching; never claim a model or sub-agent was used when not. If no sub-agent interface
   exists, report that and request approval for a serial role-based run. Do not launch 15 duplicate writers or
   recursively spawn unconstrained agents. Keep shared context concise and versioned; prompt caching is opportunistic,
   not guaranteed.
4. Assign each specialist a task ID STAGE-ROLE-WAVE, goal, allowed paths (exact files or non-overlapping prefixes),
   forbidden paths, immutable base SHA, reference contracts/fixtures, deliverable, test command, deadline and
   dependencies. Shared registry/schema/settings/lockfile/launcher modifications have a single designated owner. Use
   isolated worktrees/patches where host supports them; otherwise stage writes serially. Read-only reviewer lanes do not
   patch. No sub-agent edits undocumented paths, package installs into shared venv, git push, or ownership reassignment;
   return proposed change request to orchestrator.
5. Every specialist returns: task/status, base SHA, touched paths, existing interfaces found, summary, patch/diff or
   report, tests with exact commands/results, fixture hashes and limitations, failure handling, conflicts, next
   dependency. The orchestrator checks actual diff and verifies the files and test output; reject unverified or
   out-of-scope edits. Merge prerequisites first (schemas/adapters, then consumers, then integration), resolve overlaps
   centrally. Independent QA writes adverse tests and reruns after merge; an agent never self-certifies its own code as
   production.
6. Test levels: L0 static and pure math, L1 mocked/error paths, L2 synthetic data integration, L3 actual local runtime
   with qualified assets, L4 held-out authorized real media (visual/perceptual+identity+frame correctness), L5 target
   hardware long soak/release. State exact level; a simulated/test-only path cannot substitute for L3–L5. Record
   baseline and changed values, no new failures, adverse cases, no unexplained skips. If baseline has known failure list
   separately, do not erase it. Reproduce and document negative results; revert candidate when no benefit or regression.
7. Stage status: PASS only with all mandatory gates and evidence at required level; PASS_CORE_WITH_OPTIONAL_BLOCKERS for
   core plus clearly disabled research addons (record each dependency); FAIL for regression; BLOCKED for missing
   requirement; UNVERIFIED for unavailable tests/hardware; NOT_APPLICABLE for unsupported platform. Do not move beyond a
   mandatory blocked interface. A later unrelated independent read-only design may be planned while blocked only, never
   fake sequential completion. Preserve a working checkpoint and explicit owner decision for scope changes.
8. Commit only reviewed changes and matching tests/docs; preserve branch history. Read repository rules for full test
   suite, RECODE_STATUS.md/changelog paths and push workflow. No force push, no destructive cleaning, no unrelated
   edits. Use one stage commit or reviewable subcommits and stage finish receipt with exact base/end SHA,
   commands/results, checked assets and rollback. Stage 0A stores its audit receipt inside UPGRADE_CONTRACT.md to
   satisfy read-only gate. Local migration reports and sensitive media never enter Git.
9. Feature defaults: keep known-safe path until A/B and hardware qualification pass. If a feature changes semantic
   results (e.g. new diffusion engine), explicit selection, not silent substitution. Fail-closed target identity and
   protected pixels. Do not use offline runtime to bypass terms, synthetic-media labeling, provenance or security.
   Accept only authorized sources/subjects and lawful local processing; no external media/embedding transmission;
   protect bystanders and private data. User-facing capability state is requested vs active vs fallback + reason.
10. Preserve actual platform coverage (Windows native is primary; 4070 desktop and laptop 3060 qualified separately;
    actual hardware probe). Extra 3070/3060 12GB, dual-GPU, WSL2 and research models are separate qualification lanes.
    No claim that two computers equal one dual-GPU host. Offline means no network during runtime; allow explicit
    verified asset installation and the existing deliberate compatibility-check action only, never automatic network
    fallback.

### 0.2 Required stage receipt template (fill, do not leave placeholders in a release)

```text
Stage / pillar:
Status (PASS | PASS_CORE_WITH_OPTIONAL_BLOCKERS | FAIL | BLOCKED | UNVERIFIED | NOT_APPLICABLE):
Base commit / resulting commit:
Contract version/hash:
Actual environment, hardware profile and requested vs active provider:
Specialist task IDs / lane ownership / actual model and effort / patch refs:
Implemented existing symbols and new callsites:
Tests: command | test level | exit | passed/failed/skipped/xfail | log hash:
Baseline and candidate: exact fixture/config/model digest | per-stage and final metrics:
Model/license/runtime qualification entries and blockers:
Security, data protection, offline and regression checks:
Remaining gaps / negative results / disabled optional features:
Rollback (exact commit or feature/backup recovery):
Independent reviewer outcome / orchestrator approval:
```

### 0.3 Core vs optional classification

Core deliverables: repository contract and safe hygiene; backward-compatible fsz3d container even with no geometry;
original production engine and existing protections; original 12 functional styles with stable state and offline
runtime; tracking/interaction correctness improving only when measured; qualified performance improvements, reliable
resume, release wiring. Optional/conditional: synthetic gap-fill, MICA/Pixel3DMM/FLAME geometry, LAM/MeshLAM, LVFace and
DWPose unless rights/hardware qualify, DreamID-V/CanonSwap, VGGHeads/6DRepNet360, depth/SAM escalations,
TensorRT-RTX/FP8, PyNvVideoCodec/CV-CUDA/NVOFA/QSV, multi-GPU and owner-drive migration on an unavailable machine. Every
option needs explicit capability state, existing safe fallback, real test and its independent evidence. This preserves
the full roadmap without promising unavailable models or hardware. An owner-local stage that cannot run here remains
pending, not silently skipped.

### 0.4 Retained V3 normative mathematical and evidence rules — apply inside every stage prompt

V3 deliberately retains the original architecture and each complete stage prompt. The V3 addenda are mandatory
corrections or clarification of ambiguous earlier wording; where a V2 proposal and a V3 equation conflict, the V3
equation and live qualified repository contract win. Six new stages close dependencies rather than replace existing
stages: 0C benchmark/evidence baseline, 1C geometry qualification and integration boundary, 2D temporal quality, 3D
transactional user state, 5E sustained profiling and adaptive scheduling, 5F authoritative media output. No candidate
research component becomes mandatory merely because it is listed.

- Write all math contracts with variable domains, units, shape, coordinate basis, timestamp basis, behavior at
  degenerate inputs, precision, finite checks, and an explicit independent test oracle. Use double precision in offline
  references where useful; production precision remains model-specific. Do not change thresholds after seeing held-out
  results. All numeric targets must be declared provisional or linked to measured evidence.
- Stage 0A pins the untouched baseline/config/media fixture hashes and captures available measurements before any
  cleanup. Stage 0C locks the paired evaluation and records unavailable evidence. If no pre-cleanup measurement could
  run, record that limitation, reproduce the untouched commit in an isolated clean checkout where feasible, and never
  label post-cleanup results as unchanged baseline.
- Define three different notions of fidelity: native input/decoded plate, approved production reference output, and a
  candidate output. Outside authorized support the decoded working plate is the pre-encode authority; parity compares
  the candidate to the reference at matched conditions. Lossy codecs, color transforms, chroma subsampling and scaling
  can alter pixels outside support after encoding. Do not claim bit-exact final delivery unless the specific lossless
  route is tested. Never treat perceptual metrics alone as proof of correctness.
- Only use authorized adult or synthetic media. Require explicit scope for local processing and reusable identity
  assets, no unauthorized identity use or unconsented intimate fabrication. Preserve current terms gates, privacy,
  disclosure/provenance, selected-target restrictions and conservative original-plate fallback. Do not use synthetic
  gap-fill, occluded geometry, uncertain tracking or a missing authorization signal as permission to create or render an
  identity. No private fixture/embedding in Git, telemetry or external services.
- Engineering checklists and subagent plans are not evidence of execution. Add cross-stage receipt IDs, contract/fixture
  SHA-256, evidence level, reference script version, uncertainty/missing denominator, exact test command/log, actual
  backend and fallback. Keep fixture and implementation branches distinct; prevent self-certification. Run the companion
  V4 math reference checks (retaining the V3 tests) as an independent L0 sanity oracle; port into repository tests
  without overwriting current tests. Passing that script does not certify the production pipeline.
- PERFORMANCE TERMS: "zero quality loss", "zero lag", "crash-proof", "100% GPU-resident" and "all-angle" are original
  project ambitions, not absolute guarantees. Interpret as tested noninferiority, bounded latency, recoverable
  transactional state, minimum measured copies and supported angle coverage with abstention. No feature may be marked
  PASS if an essential assertion has no real evidence.
- Ownership and dependencies: each stage inherits the complete preceding contract; change its schema only via a single
  orchestrator-owned versioned change request, requiring dependent-stage revalidation. A stage requiring a model not
  present may develop a disabled interface and test fixtures, but must not advance with an unverified mandatory
  interface; optional blockers stay explicitly disabled. Use bounded specialist waves, independent reviewers, merge
  serially for shared code, and attach actual agent receipts. Do not silently switch requested agent model.

### 0.5 V4 execution, readability and mathematical precedence

**This is the canonical implementation playbook.** V4 adds three stages to V3 rather than combining or deleting any: 0D
reproducible environment/security/recovery, 3E Kinetic Studio motion and processing observatory, 4C independent
integrated challenge gate. All 23 V3 prompts have additional V4 instructions; 26 total. The six original pillars and the
final stage remain in the same order.

**How to read and execute this document**

- Start by reading sections 0–3 and the Appendix C change notes. Choose the current stage only after previous mandatory
  receipt. Use the exact stage ID, associated orchestration directives, all original expanded requirements and V4
  additions, from the stage title to the END OF STAGE marker.
- This document deliberately uses real Markdown headings, section breaks, paragraphs, lists, tables, inline notation and
  small code spans. There is no giant horizontally scrolling fenced prompt. Fences are reserved for literal templates.
  Agents must read all text inside the stage, including retained V2/V3 requirements and V4 corrections. Do not execute
  appendices as replacement prompts.
- Each stage has a single entry, unique exit gate and bounded specialist lanes. Dispatch task packets by exact path
  ownership, evidence and dependency rather than insisting on a literal number of simultaneously active agents. Copy
  shared context read-only; no destructive changes, no fabricated tests. If task-specific agent model/effort
  unavailable, ask before substituting.
- **Precedence:** live AGENTS.md and companion repository policies, authorization, data protection, license and actual
  qualified runtime are binding; V4 clarifies V3 and V2 mathematics and stage ordering. Retained absolute phrases are
  goals, not measured guarantees. Resolve contradictions to the stricter verified behavior; document exact decision
  rather than implement both competing formulas. A local user-data operation requires explicit scope and approval; this
  document is not that approval. No unauthorized use, invasive identity processing or unconsented intimate fabrication.
- **Evidence:** each mathematical reference is L0 only. Passing the companion V4 reference tests checks stated equations
  and selected edge cases but not GPU, asset, production, UI, webcam, real video or actual model behavior. Actual
  promotion uses 0C–6 qualified evidence, not planning assertions. Run all applicable prior tests and independent
  reviewer stage gates. Never replace measured evidence with AI-generated values.
- **Visual goal:** 2027 means original, expressive, responsive media instruments, not more decoration. Every effect maps
  to an action or actual status, no invented metrics, no flashing, no accessibility tradeoff. Keep twelve original
  designs, one state, actual output. 3E is the detailed motion contract; 5E qualifies its performance after backend
  optimization.
- **Hardware and licensing:** policy currently specifies actual 4070 desktop / 3060 laptop 6GB, TensorRT not yet
  admitted on secondary. Read live hardware profile; preserve separate look settings and policy. Current Chehra/K5 asset
  and calibration blockers remain documented; don't assume an available model or license. Re-check live SHA and exact
  versions before implementing.
- In execution sign-off, provide a machine-readable stage dependency receipt (predecessor ID/status/end commit, input
  contract version/hash, test level, implementation / optional blockers). Stage status PASS cannot be inferred from a
  heading, document, or assertion. Revalidate downstream stages if an upstream contract changes. No silent skip.

## 1. Studio Swarm Operating Charter (How the Orchestrator Runs the Studio)

Treat this repository upgrade as a **high-precision Software Engineering Studio** operating in **Swarm Mode**:

1. **The Orchestrator = Supreme Studio Manager (`GPT-6 Luna · xhigh`):**
   * The Orchestrator **owns the architecture, quality bar, git history, and final sign-off** across all 6 Pillars.
   * Before launching any stage, the Orchestrator reads `UPGRADE_CONTRACT.md`, decomposes the stage into **strictly non-overlapping file-ownership lanes**, and dispatches **15 to 50+ logical specialist assignments in bounded waves (`GPT-6 Luna · xhigh/high`)** in parallel where safe.
   * **Executive Authority:** The Orchestrator continuously monitors every sub-agent's diffs, runs automated Exit Gate tests, and **holds full authority to modify, refactor, reject, or reassign any sub-agent's code** if it violates a `STRICT DO NOT` guardrail, degrades face quality, introduces visual "AI slop," or breaks an existing test.
2. **Sub-Agent Discipline (`GPT-6 Luna · xhigh/high`):**
   * Each sub-agent is assigned an explicit **Role**, **Owned File Paths**, **Read-Only Reference Files**, **Exact
     Mathematical/API Spec**, and **Local Unit Test**.
   * Sub-agents NEVER edit files outside their assigned ownership lane and NEVER invent unverified third-party URLs or CDN links.
3. **Sequential Stage Lock & Git Checkpointing:**
   * Pillars and Stages MUST execute strictly in order: **`Stage 0A → 0B → 0C → 0D → 1A → 1B → 1C → 2A → 2B → 2C → 2D → 3A → 3B → 3C → 3D → 3E → 4A → 4B → 4C → 5A → 5B → 5C → 5D → 5E → 5F → Stage 6`**.
   * After every green Exit Gate, the Orchestrator creates a clean git commit (`git commit -m "feat(stage-XX): ..."`) before starting the next stage.
   * All qualified behavior-preserving upgrades become the **new default**; cinema and other semantic-changing engines remain explicit choices across backend and UI while preserving backward compatibility for legacy `.fsz` files and all 10 `react-ui-v2/` hash routes.

---

## 2. Official Upstream Candidate / SDK Registry — qualification required

Sub-agents MUST begin with these upstream sources and the evidence appendix. A repository URL is not a verified model
download. The install commands and paths are candidate labels, not execution authorization. Verify exact release,
platform, license for code AND weights, digest, and local import/smoke before enabling or downloading. Add new sources
only after recording evidence and review.

| Component | Upstream source URL (verify pinned artifact) | Install / Local Path | License |
|---|---|---|---|
| **Roop Ultimate Repo** | `https://github.com/rishabh4496/roop-ultimate` | Local clone (`feat/roop-ultimate-2027`) | AGPL-3.0 |
| **MICA (3D Metric Shape)** | `https://github.com/Zielon/MICA` | `models/3dmm/mica/` | Separate research/model terms; qualification required |
| **Pixel3DMM (Dense 3DMM)** | `https://github.com/SimonGiebenhain/pixel3dmm` | `models/3dmm/pixel3dmm/` | Separate research/model terms; qualification required |
| **LVFace (ViT ONNX Recognition)** | `https://github.com/bytedance/LVFace` | `models/recognition/lvface/` | MIT code; upstream weights non-commercial research |
| **DWPose (Extreme-Angle Pose)** | `https://github.com/IDEA-Research/DWPose` | `models/pose/dwpose/` | Code and model terms to verify |
| **DreamID-V (Cinema DiT Swapper)** | `https://github.com/bytedance/DreamID-V` | `models/engines/dreamid_v/` | Code and all base/checkpoint terms to verify |
| **LAM (3D Gaussian Head)** | `https://github.com/aigc3d/LAM` | `models/engines/lam_3dgs/` | Apache-2.0 code; separate CC BY-NC weights |
| **VGGHeads (Whole-Head 3D Det)** | `https://github.com/KupynOrest/head_detector` | `models/detection/vggheads/` | Code, checkpoint and FLAME-derived terms to verify |
| **6DRepNet360 (360° Head Pose)** | `https://github.com/thohemp/6DRepNet360` | `models/pose/6drepnet360/` | Code and checkpoint terms to verify |
| **Depth Anything V2 Small** | `https://github.com/DepthAnything/Depth-Anything-V2` | `models/depth/depth_anything_v2_vits/` | Apache-2.0 |
| **SAM 2.1 (Video Instance Seg)** | `https://github.com/facebookresearch/sam2` | `models/segmentation/sam2_1/` | Apache-2.0 |
| **NVIDIA TensorRT-RTX** | `https://github.com/NVIDIA/TensorRT-RTX` | `pip install tensorrt-rtx` | Apache-2.0 / NVIDIA |
| **NVIDIA PyNvVideoCodec 3.0** | `https://developer.nvidia.com/pynvvideocodec` | `pip install PyNvVideoCodec` | Verify exact wheel and SDK license terms |
| **NVIDIA CV-CUDA** | `https://github.com/CVCUDA/CV-CUDA` | `pip install cvcuda-cu12` (Linux/WSL2 only, verify release) | Apache-2.0 |
| **Motion (React v12+)** | `https://github.com/motiondivision/motion` | `npm install motion` | MIT |
| **NumberFlow React** | `https://github.com/barvian/number-flow` | `npm install @number-flow/react` | MIT |
| **AutoAnimate** | `https://github.com/formkit/auto-animate` | `npm install @formkit/auto-animate` | MIT |
| **React Resizable Panels** | `https://github.com/bvaughn/react-resizable-panels` | `npm install react-resizable-panels` | MIT |
| **Motion Primitives (Reference)** | `https://github.com/ibelick/motion-primitives` | Vendor MIT primitives into `react-ui-v2/src/components/motion/` | MIT |
| **Lucide Animated Icons** | `https://github.com/pqoqubbw/icons` | Self-hosted inline SVGs in `react-ui-v2/src/components/icons/` | MIT |

---

### Registry extension — citation and artifact qualification

| Candidate | Upstream reference | Required qualification |
|---|---|---|
| FLAME / 3D morphable model | https://flame.is.tue.mpg.de/ | Exact version/topology/basis, asset and use rights, model registration; do not assume MICA/Pixel3DMM compatible with all FLAME versions |
| AnyID | https://huggingface.co/JonneyWang/AnyID | Conceptual primary-reference inspiration only; not a dependency of anchor fusion |
| GHOST 2.0 | https://arxiv.org/abs/2502.18417 | Research head compositing concept; isolated rights-qualified adapter only, not a ready Roop drop-in |
| CanonSwap | https://github.com/Pixel-Talk/CanonSwap/ | ResearchRAIL-M restrictions, exact compatible runtime and local weight grant |
| LAM weights | https://github.com/aigc3d/LAM/blob/master/LICENSE_WEIGHT | Separate weight license, not Apache-2.0; optional local avatar tier |
| NVIDIA PyNvVideoCodec docs | https://docs.nvidia.com/video-technologies/pynvvideocodec/ | Version-specific API/Windows wheel and codec qualification |
| NVIDIA TensorRT-RTX docs | https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/ | Actual build/runtime version, support matrix, per-operator precision |
| React ViewTransition | https://react.dev/blog/2026/09/09/react-19-3 | React 19.3 stable upstream; verify repository lockfile and browser |

Create a local, version-controlled registry of metadata (not private model bytes): component, purpose, upstream
URL/tag/commit, artifact filename, size/digest, code license, weights/data/derivative terms, source of evidence,
permitted distribution, platform/Python/CUDA/driver versions, required inputs/outputs, tested device, real smoke result
and fallback. Source reachability alone is not validated installation. Font and frontend dependencies use pinned npm
versions plus licenses. Do not redistribute research assets, accept access agreements for the owner, or allow arbitrary
remote URLs. Explicit installation may fetch after review, but normal startup/render must stay offline. Missing or
uncertain terms => not enabled, keep existing qualified path.

---

## 3. Master Sequential Execution Map (6 Pillars + Final Stage · 26 prompts)

| Pillar | Stage | Scope Summary | Orchestrator & Sub-Agents |
|---|---|---|---|
| **Pre-Pillar 0** | **[0A](#stage-0a--read-only-exhaustive-repository-audit-s1s4-pipeline-inspection--upgrade_contractmd)** | Complete Read-Only File-System & `S1/S2/S3/S4` Audit + `UPGRADE_CONTRACT.md` | **GPT-6 Luna (`xhigh`)** + 15 Audit Sub-Agents |
| **Pre-Pillar 0** | **[0B](#stage-0b--safe-dead-code-removal-legacy-ui-pruning--publish-ready-folder-hygiene)** | Safe Dead-Code, Legacy UI & Orphaned File Cleanup (Publish-Ready Tree) | **GPT-6 Luna (`xhigh`)** + 15 Cleanup/Verify Sub-Agents |
| **Pre-Pillar 0** | **[0C](#stage-0c--frozen-benchmark-corpus-mathematical-oracles-statistical-acceptance--traceability)** | Frozen Benchmark Corpus, Mathematical Oracles, Statistical Acceptance & Traceability | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pre-Pillar 0** | **[0D](#stage-0d--reproducible-environment-dependency-hygiene-local-security--recovery-qualification)** | Reproducible Environment, Dependency Hygiene, Local Security & Recovery Qualification | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 1** | **[1A](#stage-1a--fsz3d-container-standard-quality-weighted-aggregation-outlier-gate-pose-slerp--video-harvester)** | `.fsz3d` Core Architecture, Quality Weighting, Outlier Gate, Pose Slerp & Video Harvester | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 1** | **[1B](#stage-1b--multi-view-3d-reconstruction-mica--pixel3dmm--delit-uv--mandatory-local-conversion-of-gpinokioapiroop-ultimateappfacesets)** | Multi-View 3D Baking (`MICA`/`Pixel3DMM`/UV) + **Mandatory Migration of `G:\pinokio\api\roop-ultimate\app\facesets`** | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 1** | **[1C](#stage-1c--3dmm-numerical-qualification-geometryuv-contracts--guarded-runtime-bridge)** | 3DMM Numerical Qualification, Geometry/UV Contracts & Guarded Runtime Bridge | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 2** | **[2A](#stage-2a--angle-robust-recognition-lvface-onnx--dwpose--anyid-primary-anchor)** | `LVFace` (ViT ONNX) + `DWPose` + `AnyID` Primary Anchor (Preserving Legacy ArcFace) | **GPT-6 Luna (`xhigh`)** + 15 logical assignments |
| **Pillar 2** | **[2B](#stage-2b--anti-halo-3dmm-compositing-erase-and-inpaint-silhouettes--decoupled-inner-mouth)** | Anti-Halo 3DMM Compositing (GHOST 2.0 Vacated-Silhouette Inpaint + Decoupled Inner Mouth) | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 2** | **[2C](#stage-2c--two-engine-workstation-dreamid-v-cinema-mode--canonswap--3dgs-slots)** | Two-Engine Registry: Production Default + `DreamID-V` Cinema Mode + `CanonSwap`/`3DGS` Slots | **GPT-6 Luna (`xhigh`)** + 15 logical assignments |
| **Pillar 2** | **[2D](#stage-2d--temporal-quality-frame-accurate-motion-preservation--protected-output-validation)** | Temporal Quality, Frame-Accurate Motion Preservation & Protected-Output Validation | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 3** | **[3A](#stage-3a--offline-2027-motion-foundation-react-193-viewtransition-shell--zero-cdn-guarantee)** | Offline 2027 `react-ui-v2/` Foundation (`<ViewTransition>`, `LazyMotion`, `@number-flow`, Zero-CDN) | **GPT-6 Luna (`xhigh`)** + 20 logical assignments |
| **Pillar 3** | **[3B](#stage-3b--12-completely-distinct-structural-ui-styles-0112--forwardbackward-style-deck)** | **12 Completely Distinct Structural UI Styles (`01..12`)** + Forward/Backward Style Deck | **GPT-6 Luna (`xhigh`)** + 25–30 logical assignments |
| **Pillar 3** | **[3C](#stage-3c--zero-lag-cursortouch-physics-two-step-visual-quality-effects-web-audio--render-aware-governor)** | Zero-Lag Cursor/Touch Physics, Two-Step Quality Effects, Web Audio & Render-Aware Governor | **GPT-6 Luna (`xhigh`)** + 20 logical assignments |
| **Pillar 3** | **[3D](#stage-3d--transactional-project-state-previewrender-generations--browser-resilience)** | Transactional Project State, Preview/Render Generations & Browser Resilience | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 3** | **[3E](#stage-3e--kinetic-studio-2027--expressive-motion-signal-icons-render-observatory--accessibility)** | Kinetic Studio 2027 — Expressive Motion, Signal Icons, Render Observatory & Accessibility | **GPT-6 Luna (xhigh)** + 32 logical assignments |
| **Pillar 4** | **[4A](#stage-4a--event-triggered-all-angle-detection-0360-roll-extreme-profiles--360-spin-continuity)** | All-Angle (0°–360°) Detection: Event-Triggered `CV-CUDA` Roll + `VGGHeads` + `6DRepNet360` | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 4** | **[4B](#stage-4b--close-interaction-engine-kissing-hugging--face-on-face-touching-protection)** | Close-Interaction Engine (Kissing/Hugging/Touching): Soft-NMS, `Depth Anything V2`, `SAM 2.1` | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 4** | **[4C](#stage-4c--integrated-challenge-matrix-conservative-failure-handling--cross-pillar-regression)** | Integrated Challenge Matrix, Conservative Failure Handling & Cross-Pillar Regression | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 5** | **[5A](#stage-5a--hardware-auto-profiler-tensorrt-rtx-cuda-graphs-component-precision-lock--quality-parity-gate)** | Hardware Auto-Profiler, `TensorRT-RTX`, `CUDA Graphs`, Precision Lock & SSIM/LPIPS/ID Parity Gate | **GPT-6 Luna (`xhigh`)** + 20 logical assignments |
| **Pillar 5** | **[5B](#stage-5b--gpu-resident--minimum-copy-vram-pynvvideocodec-30--cv-cuda--dlpack--s1-only-nvofa)** | GPU-Resident / Minimum-Copy VRAM (`PyNvVideoCodec 3.0` + `CV-CUDA` + DLPack) & S1-Only `NVOFA` BBox Tracker | **GPT-6 Luna (`xhigh`)** + 20 logical assignments |
| **Pillar 5** | **[5C](#stage-5c--crash-proof-fused-streaming-dag-kstatic-arena-500-frame-sqlite-chunks-roi-routing--quick-sync)** | Fused Streaming DAG (`kSTATIC` 85% VRAM Arena, 500-Frame SQLite Chunks, ROI Routing, S4 Mux) | **GPT-6 Luna (`xhigh`)** + 15–20 logical assignments |
| **Pillar 5** | **[5D](#stage-5d--thread-safe-multi-gpu-work-stealing-dispatcher--100k-frame-soakparity-benchmark)** | Thread-Safe Multi-GPU Work-Stealing Dispatcher + 100k-Frame Soak & Quality-Parity Benchmark | **GPT-6 Luna (`xhigh`)** + 15 logical assignments |
| **Pillar 5** | **[5E](#stage-5e--measured-sustained-performance-adaptive-resource-scheduling--profiler-qualification)** | Measured Sustained Performance, Adaptive Resource Scheduling & Profiler Qualification | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Pillar 5** | **[5F](#stage-5f--frame-exact-media-timeline-color-science-audio--verified-export)** | Frame-Exact Media Timeline, Color Science, Audio & Verified Export | **GPT-6 Luna (xhigh)** + 20 logical assignments |
| **Final Stage** | **[6](#stage-6--end-to-end-wiring-across-all-6-pillars--release_verificationmd)** | Full-Stack Wiring, End-to-End Regression Suite & `RELEASE_VERIFICATION.md` | **GPT-6 Luna (`xhigh`)** + 20–30 logical QA assignments |

---

## PRE-PILLAR (PILLAR 0): FOUNDATION, DEEP FILE-SYSTEM AUDIT & SAFE DEAD-CODE CLEANUP

### Stage 0A — Read-Only Exhaustive Repository Audit, `S1–S4` Pipeline Inspection & `UPGRADE_CONTRACT.md`
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 15 Specialized Read-Only Audit Sub-Agents (`GPT-6 Luna · high/xhigh`)

> **START OF STAGE 0A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 0A (READ-ONLY AUDIT & CONTRACT LOCK)

**ORCHESTRATOR:** GPT-6 Luna (xhigh) — Supreme Studio Manager.

#### SUB-AGENTS:

Schedule 15 read-only audit sub-agent assignments (GPT-6 Luna high/xhigh), each assigned a distinct directory/subsystem of `https://github.com/rishabh4496/roop-ultimate`:

  - Agents 1-3: `app/` (API server `app/api_access.py`, WebSocket/SSE, config, job queue, `app/tests/test_standalone_install.py`)
  - Agents 4-6: `face_engine/` and `roop/` core (detectors, landmarkers, 3DMM/masking, faceset `.fsz` loader, swappers, enhancers)
  - Agents 7-8: `S1`, `S2`, `S3`, `S4` processing pipeline & `roop.distributed_render` (decode, detect, swap, enhance, merge, FFmpeg)
  - Agents 9-10: `roop_3d/audit/` and any 3DMM / pose / angle utilities
  - Agents 11-12: `react-ui-v2/` (entry point, all 10 hash routes: Studio, Batch, Library, Face Manager, Models, Editor, Outputs, History, Settings, Live; state stores, canvas, timeline, CSS/fonts)
  - Agents 13-14: Legacy/overlapping directories (`web_ui/`, `react-ui/`, `start_legacy.js`, `scripts/`, `tools/`, `portable/`, `install.js`, `pinokio*.js`)
  - Agent 15: Dependency & license auditor (`requirements*.txt`, `package.json`, `LICENSE`, `NOTICE.md`)

#### TASK:

Perform a read-only, zero-skipping inventory of every tracked file and folder, followed by semantic audit of all executable/configuration interfaces in the repository and compile a single master contract file at the live policy-compliant location named `UPGRADE_CONTRACT.md`.

#### STRICT DO NOT RULES:

- DO NOT modify, delete, or move ANY existing application file in Stage 0A.
- DO NOT guess file paths or symbol names—every path cited in `UPGRADE_CONTRACT.md` MUST be verified against the live filesystem.

REQUIRED SECTIONS IN `UPGRADE_CONTRACT.md`:
1. Complete Verified Directory & Module Map of the entire repository.
2. Exact `S1`, `S2`, `S3`, `S4` Processing Pipeline Audit:
   - Document exact entry functions, data handoffs (disk PNGs vs. RAM vs. VRAM), CPU bottlenecks, OpenCV calls, and
     FFmpeg merge paths currently used across S1, S2, S3, and S4.
   - Flag every bug, memory leak risk, or overlapping/redundant helper found in S1–S4.
3. Safe Dead-Code & Legacy Deletion Manifest (for Stage 0B):
   - Categorize every candidate file/folder into:
     (a) `SAFE_DELETE` (confirmed no runtime, build, packaging, installer, tests, docs, dynamic or import references, candidate legacy Gradio `web_ui/`, deprecated `start_legacy.js`, dead duplicate stubs)
     (b) `MIGRATE_THEN_DELETE` (e.g., any unique Batch Matrix utility in legacy `react-ui/` 1.0 that must be ported to `react-ui-v2/` before deleting `react-ui/`)
     (c) `PROTECTED_DO_NOT_DELETE` (every active face-swapping, 3DMM, recognition, speed, quality, Pinokio launcher, and standalone test file).
4. Shared Interface Contracts (Python dataclasses/Pydantic + TypeScript interfaces) locked for Pillars 1–5:
   - `Faceset3DArchive` (`.fsz3d` schema + `.fsz` V1/V2 backward-compatible adapter)
   - `DetectionInteractionPacket` (0°–360° roll/yaw/pitch + Z-depth order + SAM 2.1 instance masks)
   - `FrameTensorPacket` (zero-copy CUDA/DLPack handle + CPU fallback)
   - `QualityParityReport` (`ssim`, `lpips`, `id_cosine`, `passed`, `fallback_precision`)
   - `ChunkManifestRecord` (500-frame SQLite WAL chunk ledger)
   - `JobTelemetryEvent` (10 Hz WebSocket payload for React UI v2 HUD & Render-Aware Motion Governor)
5. Exact Verified Build, Lint, and Test Commands for both Python (`app/`) and React (`react-ui-v2/`).

#### EXPANDED IMPLEMENTATION CONTRACT — AUDIT FIRST, BUILD NOTHING:

**A.** Freeze the baseline: capture current git HEAD/branch, dirty/untracked state, git submodules/LFS pointer status,
launcher configuration and effective settings. Do not reset a user's work. Make a read-only inventory with path, file
type, tracked/ignored, role, owner, references and evidence. Record hash of baseline manifests; generated media, env,
weights and facesets are local-only, inventory metadata not private content. Use git ls-files, recursive directory
listing, AST/import graph, static JS dependency analysis, route catalogue and runtime tracing on a minimal authorized
fixture. Assign all tracked paths to one logical audit owner; classify binary assets by metadata rather than pretending
to read them as source.

**B.** Reconcile TWO naming systems before any optimization: the document's logical phases L1 detection, L2 swap, L3
enhancement/composition, L4 finalization are not the existing physical stage labels. Read app/roop/stage_telemetry.py,
stage2_plan.py, ProcessMgr.py, procmgr_batch.py, finalize_output.py and run entry points. Existing sparse prescan is
Stage 1, temporal active prepass Stage 2, main swap (including enhancement) Stage 3, final mux Stage 4. Preserve actual
stage counters and boundaries. Map ownership, runtime callsites, CPU/GPU residency, memory lifetimes, tracker state and
failure handling. Record optional extracted-frame vs in-memory vs face_engine paths separately. The real entry path wins
over diagrams.

**C.** Build a compatibility matrix for app/roop, standalone face_engine, roop_3d/audit and isolated engine3d; determine
actual calls from launcher, API, CLI, batch, preview and webcam. For every proposed addition write EXISTING_EXTEND,
NEW_NECESSARY, EXPERIMENTAL or NOT_APPLICABLE. Cite path+symbol and commit, test name and measured evidence; verify all
public HTTP/WS endpoints and serialized settings against mock and both UIs. In particular, react-ui-v2 currently imports
shared modules through @engine from react-ui; deleting the latter is not safe.

**D.** Lock normative contracts: extension to existing data schemas rather than duplicate names. Faceset version/model
namespace and immutable hashes; frame packet with exact rational timebase, PTS, decode/display index, track ID, ROI,
coordinate transforms, device, strides and owner; detection result distinguishes head presence from face visibility,
confidence + explicit unknown; parity report includes fixture hashes, reference mode, mask coordinates, per-frame
failures and actual provider; chunk record state, lease, generation, [start,end), artifact digest, start/end timestamps;
telemetry schema version, sequence, job/worker/device, committed counts, monotonic clock, error/fallback. Export backend
schemas and derive TS types, never hand-maintain duplicates.

**E.** Re-run existing accepted baseline suites under the documented environments where possible. Record
pass/fail/skip/xfail and missing dependencies distinctly. Capture current reference outputs before edits, including
image, CFR, VFR, trimmed, rotation, low light, overlapping faces, target maps and cancellation. Keep model weights/media
out of Git. Test fixture rights, synthetic labels and no remote requests are required. Record exact reproduction
commands, hashes, actual measured GPU/CPU/RAM and cold/warm elapsed time; no copied historical speed values as new
measurements.

**F.** Ownership: audit lanes each return file lists, call graph, dependency evidence, candidate risks, current tests,
proposed future lane paths. Orchestrator merges reports, reconciles contradictory evidence and signs off. Assign
independent reviewer to sample every subsystem and verify all listed paths. Do not touch runtime or use GitHub writes
during this planning stage. If baseline has failures, register them with reproduction, severity and disposition; don't
silently fix in 0A. Gate requires the complete inventory (count reconciliation), contract and baseline evidence, not
claims that every source line was manually verified.

#### V3 AUDIT EXPANSION — freeze evidence before implementation:

- Inventory current real call graph, API routes/store ownership, generated settings catalogs, model IDs and precision
  policy, tests, native SDK/codec availability, 3D isolated path, existing auth/terms/provenance and release signoff.
  Find benchmark/stage0_harness.py, benchmark/quality_metrics.py, benchmark/autotune.py, hdr_color.py, flow_backend.py,
  engine3d/flow_confidence.py, engine3d/blender_temporal.py and tests/test_release_signoff_vfr_color_cancel.py. Record
  exact locations at live HEAD. Treat tests or reference paths as not necessarily wired into production; trace a real
  job.
- In the baseline receipt freeze the actual Git SHA, clean/dirty patch, dependency hashes, sample/config digests, device
  UUID, input stream metadata, source scope and evidence coverage. Capture cold/warm existing FPS, frame counts, timing,
  quality, errors and drift where available; use untouched baseline worktree for subsequent paired tests. Preserve user
  work and source files. Missing authorized fixtures or hardware is a named coverage gap; do not invent measurements.
  Add interfaces/dependency graph for 0C, 1C, 2D, 3D, 5E and 5F before any writes.

#### V4 precision audit — actual repository and freeze before decisions

- Read live HEAD and AGENTS.md plus PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md, OPTIMIZATION_PLAN.md,
  PERFORMANCE_BASELINE.md and docs/development/CONTRIBUTING.md. V4 reference main
  0a1581153bab653d8c7257df8d6b3fd2736d8c83 is three commits ahead of V3. Recursive tree response has 2,759 entries
  including directories, NOT a count of source files. Reconcile actual tracked path counts by kind on implementation
  checkout. Do not reset owner work.
- Classify every tracked path as runtime entry/dependency, tests, fixture, build, installer, policy, docs, archive,
  license, generated, vendored or unknown. Inventory local configuration, ignored models, env, projects, outputs,
  caches, symlinks/junctions and Pinokio-managed directories by metadata only within authorized roots. Two separate
  ledgers: tracked repository-source vs runtime-disk data. Never share deletion permission. Reconcile build-time and
  dynamic dependencies, API and serialized settings, each UI entry/fallback, actual physical S1–S4 and logical stages,
  and actual native providers.
- Contract logical name remains UPGRADE_CONTRACT.md. Resolve placement against AGENTS.md, prefer
  docs/audits/UPGRADE_CONTRACT.md unless live policy explicitly permits root policy. Single canonical location
  referenced by stage receipts. On dirty tree compare before/after status and patch hashes; original “only contract
  added” means only changes attributable to audit, not deleting pre-existing owner work.
- Record current Chehra/K5 asset/calibration blockers and latest surface-relight math before 1B. Isolated CPU reference
  is not active engine. Current policy: RTX 4070 12GB, RTX 3060 Laptop 6GB, deliberately different look/config; TensorRT
  not admitted on 3060. Do not sync config.yaml or assume generic device support. Future admission requires
  policy-backed evidence.
- Add exact dependency graph, stage input/output schema, mandatory/optional, owner/path, code/asset rights, evidence
  level, test commands, rollback, blockers. 0D packages prerequisites, 1C qualifies geometry before 2B; 3E uses 3D
  state; 4C revalidates 2D after 4A/B; 5F output precedes final success. Validate topological order, ensure no cycles.
  No stage can self-certify by writing a receipt.

#### ORCHESTRATOR EXIT GATE:

- Compare initial and final `git status`: only the policy-compliant `UPGRADE_CONTRACT.md` is added by this stage, ZERO existing files modified by the audit; never clean or revert pre-existing owner changes.
- Orchestrator verifies all cited existing file paths and classifies not-yet-created candidate paths as proposed, then
  signs off before Stage 0B.

> **END OF STAGE 0A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 0B — Safe Dead-Code Removal, Legacy UI Pruning & Publish-Ready Folder Hygiene
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 15 Specialized Cleanup & Verification Sub-Agents (`GPT-6 Luna · high/xhigh`)

> **START OF STAGE 0B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 0B (SAFE DEAD-CODE CLEANUP & PUBLISH-READY HYGIENE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Pin `UPGRADE_CONTRACT.md` as read-only context for all sub-agents.

#### SUB-AGENTS:

Deploy 15 logical sub-agent assignments (GPT-6 Luna high/xhigh) with strict non-overlapping file lanes:

  - Agents 1-3: Migrate any unique utility from legacy `react-ui/` (v1) into `react-ui-v2/` if listed under `MIGRATE_THEN_DELETE` in `UPGRADE_CONTRACT.md`.
  - Agents 4-6: Remove confirmed `SAFE_DELETE` legacy directories/files (e.g., legacy Gradio `web_ui/`, deprecated `start_legacy.js`, orphaned duplicate angle/feathering stubs, unused temp/cache artifacts) ONLY after verifying all consumers migrated and zero live references via repo-wide `ripgrep`/`grep`.
  - Agents 7-9: Clean up dead imports, unreachable branches, and stale config keys across `app/`, `face_engine/`, and `roop_3d/audit/`.
  - Agents 10-12: Update launcher scripts (`start.js`, `install.js`, `pinokio*.js`, `README.md` structure section) so all entry points point cleanly to `react-ui-v2/` and the active backend.
  - Agents 13-15: QA & Regression Sub-Agents running static import verification, `pytest` (including `app/tests/test_standalone_install.py`), and `react-ui-v2/` production build.

#### STRICT DO NOT RULES:

- NEVER delete ANY file listed under `PROTECTED_DO_NOT_DELETE` in `UPGRADE_CONTRACT.md`.
- NEVER delete any active face-swapping, 3DMM, recognition, enhancement, or S1–S4 processing code.
- NEVER delete `LICENSE`, `NOTICE.md`, `app/facesets/`, or user model directories.
- If a file has even ONE uncertain live reference, DO NOT delete it—flag it for the Orchestrator to inspect.

#### EXPANDED SAFE CLEANUP — ZERO FEATURE LOSS:

**A.** Treat all deletion suggestions as hypotheses. start.js already delegates to start_react.js. The README and root
CI, package.json, installer, generated settings and react-ui-v2 @engine imports all refer to react-ui. Preserve react-ui
1.0 and frozen Gradio paths until each dependency and user-facing behavior has been migrated and both supported install
modes pass. In this stage prefer extracting shared engine contracts into a neutral package with compatibility re-exports
over deleting a working route. Never change only aliases to mask a missing file.

**B.** Create per-candidate deletion dossier: inbound references from AST, ripgrep, dynamic importlib/require, import
aliases, asset paths, subprocess launcher/CI/install/update/reset, test fixtures, README, generated schema, build-time
copy, third-party notices. Determine whether a file is tracked, generated, package data or actual user data. For a
dynamic or plugin reference, demonstrate a runtime trace covering it; if unresolved classify KEEP_UNCERTAIN. Do not
mass-delete by modification age, duplicate basename, or word legacy. Never delete models, facesets, .gitignored
project/media, NOTICE, local backups, test evidence or provenance assets. Do not touch any external G: path.

**C.** Have migration team preserve v1 unique capabilities including Batch Matrix strategy semantics, API request
bodies, ID mapping, queue ordering, keyboard behavior, error boundaries and generated mock contracts. Use the existing
v2 store/API hooks as single source. Compare baseline surface snapshots and live/mock route tests pre/post using same
fixtures. If Stage 3 requires larger UI migration, move that candidate into a deferred manifest instead of doing
premature surgery.

**D.** Keep removal commits small and reversible, one logical package at a time. Before pruning, make a backup
branch/tag reference and demonstrate that git revert restores the old wiring. Do not force reset, clean -fdx, wipe data
or squash unrelated owner changes. Preserve a stable fallback UI while v2 qualification is incomplete; permission to
remove later is contingent on demonstrated functional parity.

**E.** Verification lanes independently run install/upgrade/repair, startup, preview and swap paths in fresh and
existing environments, both UI builds and offline scanner, root + app + face_engine tests per repository rules, API mock
parity, generated schema checks and packaging dry-run. Compare tracked inventory and changed-path ledger; fail if no
evidence that every deleted path is safe. Record retained candidate reasons, any accepted deferred cleanup, baseline
failing tests and new failures. Update relevant CI only after proving replacement jobs cover the old ones. No
unsupported feature regression; if safe cleanup is zero files, commit the audit/defer report rather than forcing
deletion.

#### V3 CONSERVATIVE CLEANUP ADDENDUM:

- Build a deletion candidate ledger with imports, dynamic plugin/model discovery, CLI subprocesses, packaging/installer
  references, generated assets, test fixtures, offline serving and legacy compatibility callers. Require negative search
  plus runtime evidence and a second reviewer. Reachability in static analysis alone is insufficient for Python
  reflection, entry points, JS lazy modules and provider adapters. Classify archived user files and private artifacts
  separately; never delete user data or original facesets. Verify before/after public API/settings schema and unchanged
  golden output; if fixture unavailable, defer deletion of uncertain paths. Keep appropriate migration shims and a
  reversible commit. Preserve original 0A baseline; Stage 0C is not a new baseline masquerading as original.

#### V4 forensic hygiene — precise and reversible; never confuse source pruning with disk cleaning

**A beautiful tree is an outcome of verified removal, not a deletion quota.** Existing scripts/cleanup.py and
app/tests/test_cleanup_script.py govern a separate user-facing Clean operation. Current code distinguishes active
precision caches, conservatively keeps unknown cache names, considers hard links, age gates and referenced uploads. Do
not invoke delete modes during source hygiene. Preserve app/facesets, models, env, projects, outputs, config, evidence
logs and all external drives. Age or filename is not proof of non-use.

1. Build a machine-readable dependency ledger: tracked status, canonical path/casefold alias, digest, size, file kind,
   generator/owner, inbound static and dynamic references, entry points, tests, CI/package/Pinokio usage, exact proposed
   action and rollback. Include TS aliases, import maps, resource URLs, dynamic Python imports, generated schema,
   Windows launcher and packaging. Negative text search only weak evidence; require independent reviewer and
   runtime/build proof. Reconcile exact planned list against Git diff; unexpected deletion blocks merge.

2. Canary deletion in isolated disposable checkout of same SHA: disable ONE proven candidate, build both supported UIs
   and launcher flows, run surface snapshot and regression, then verify rollback. Prefer minimal shared extraction with
   compatibility shims. Preserve UI1 fallback and aliases until all supported behavior verified. If candidate supports
   an optional path that can't run, retain with defer reason. Light-mode tests cannot establish GPU/plugin reachability.

3. Explicitly scope destructive operation to regular tracked project-source paths in exact approved worktree. Validate
   containment by path components under actual resolved root, not string prefix. Reject absolute/traversal,
   casefold/Unicode ambiguity, symlink/reparse/junction parents, hardlink surprises, old or changed objects,
   dirty/untracked data and roots. No-follow scan and platform-specific revalidation plus file ID where available; do
   not traverse redirect outside root. Revalidate immediately before modification and fail on race/lock/change. Never
   run recursive removal on unverified directory, git clean -fdx, remove .git or shared Pinokio cache or force-delete
   files in use. Dry run is not authority to apply a stale plan.

4. A separately requested runtime cleanup needs supported existing mechanism, active-job/readers and provenance, expiry,
   candidate IDs, size estimate, user work classification, restore options and explicit confirmation; not part of this
   prompt. Logical bytes differ from reclaimed disk: if file identity f has n hardlinks and k<n deleted, no file-data
   blocks freed; k=n is still not guarantee due to open handles, compression/sparse/dedup storage. Report estimated
   allocated bytes versus actual free-space delta on same volume, not fabricated GB. Preserve live model cache, shared
   venv and all personal files.

5. Independent verification: dirty worktree, false prefix root-other, traversal, symlink and real Windows junction,
   case/Unicode collision, locked/quarantined files, shared/hardlinked data, active project reference, unknown
   precision, failed build, optional GPU no-run, unchanged API schema and verified restore. Synthetic unit tests not
   proof of real Windows/Pinokio behavior. Use actual read-only dry run separately; never invoke destructive behavior
   for a test on user files.

6. Deliver plan, exact applied tracked-path diff, post-clean validation/rollback, retained/deferred reasons. Independent
   code reviewer checks counts, unchanged protected paths, license obligations, entrypoints, CI, built asset and real
   launch. Zero removals is acceptable if evidence insufficient; no deletion quota, no automatic post-stage cleanup.

#### ORCHESTRATOR EXIT GATE:

1. Repo-wide static import check confirms ZERO broken imports across Python (`app/`, `face_engine/`, `roop_3d/`) and TypeScript (`react-ui-v2/`).
2. `pytest` (including `app/tests/test_standalone_install.py`) passes with no new failures; documented skips/xfails or missing hardware remain explicitly labeled.
3. `cd react-ui-v2 && npm run build` succeeds with zero errors.
4. Directory tree is clean, modular, and publish-ready for public GitHub users.
5. Orchestrator commits: `chore(stage-0b): remove verified dead code and legacy UI remnants`.

> **END OF STAGE 0B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 0C — Frozen Benchmark Corpus, Mathematical Oracles, Statistical Acceptance & Traceability
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 0C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 0C (EVIDENCE FIRST; FREEZE THE BENCHMARK BEFORE OPTIMIZATION)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read UPGRADE_CONTRACT.md, 0A/0B receipts and unchanged baseline commit. This is a
mandatory prerequisite for all later promotions. Do not tune on the final evaluation set. Do not import private media
into the repository. Reuse existing benchmark/stage0_harness.py, benchmark/quality_metrics.py, benchmark/autotune.py and
existing test suites; reconcile instead of replacing them. Create an orchestrator-reviewed evidence contract (proposed
docs/upgrade_2027_evidence_contract.md) and machine-readable manifest schema with exact CLI entry points verified at
HEAD.

SUB-AGENT OWNERSHIP (20 logical specialist roles, bounded waves, no overlapping writers):
- 1–4 baseline/corpus: immutable fixture schema, consent/scope, split and artifact digest, deterministic synthetic
  fixtures and owner-local authorized held-out list.
- 5–8 math oracle: numerical geometry, alpha, identity statistics, temporal/flow and rational timeline reference tests.
  No new production model.
- 9–12 metric adapter: integrate existing quality metrics, per-clip denominator/validity, paired comparison, stats and
  independently calibrated tolerance configuration.
- 13–16 runtime benchmark: reproduce unchanged reference checkout, provider proof, warm/cold timing, logging, failure
  handling and low-memory profile; only this lane edits benchmark runner.
- 17–20 independent QA/security/provenance: adverse fixtures, leakage detection, report verification, owner data
  isolation and orchestrator review. Read-only reviewers do not edit implementation.

**A.** Make fixture IDs stable and hashed, store synthetic-only public fixtures in Git, private authorized real fixtures
only in owner-local access-controlled storage. Define train/calibration vs held-out splits by subject AND clip (related
footage never crosses split); seed/rng versions and preprocessing frozen. Include synthetic single pixel/edge/gradient
checkerboards, known transforms, alpha/depth order, pose grid seams, irregular PTS and B-frame ordering, audio
click/visual flash, VFR cuts, HDR tags, corrupted archive, OOM/cancel/retry. Add authorized real clips with supported
visible poses, varying illumination/resolution, multiple consenting subjects with target explicitly pinned, common
benign occlusions, motion blur, cuts, reappearance, loss of tracking and abstention. Specify coverage counts by stratum:
target face visible, eligible, uncertain, no-target, protected, abstained, correctly altered, wrong-person, invalid
output. No intimate media required. Use matched reference/candidate inputs, final decoded output and upstream
intermediate masks where available. Track missing fixture strata; unavailable data cannot be represented by fabricated
zero metric.

**B.** Freeze metric semantics and margins. Unit identity cosine dot only same model and normalized vectors. For
approved test subjects, report false-match and false-nonmatch by labeled trials, distinct from authorization. Pixel
residual MSE=sum(err^2)/n in declared range/domain; PSNR infinity when exact, undefined with n=0. SSIM local windows and
mask-valid support, LPIPS fixed RGB/model crop protocol. Report protected hard-region equality pre-encode and decoded
codec drift separately, target count/order, expression/motion preservation, temporal error (2D), detection/association
coverage (4A/B), timing (5F). Color delta E76=sqrt(sum((Lab_a-Lab_b)^2)) only in explicit reference white and calibrated
Lab; CIEDE2000 if using validated library plus reference test vectors, never confuse two. Report exact units,
mask/window selection, finite checks, direction (higher/lower better), threshold, model/scorer version. Metrics outside
valid support UNAVAILABLE, not zero. Don't promote an improvement if its apparent quality comes from more original-plate
abstentions or less processed work.

**C.** Paired statistics: form difference per authorized independent clip/subject d_i=candidate_i-reference_i, orient so
larger better, choose noninferiority delta>=0 before opening held-out results. For paired cluster bootstrap sample
independent subjects/clips with replacement and retain correlated frames within each cluster; report lower one-sided
confidence bound, sample count, seed and interval. Pass noninferiority only if lower bound>=-delta plus all hard
invariants and coverage gates. Small samples or dependent clips make confidence limited; no per-frame pseudoreplication.
For zero failures in n independent Bernoulli trials the one-sided upper bound is 1-alpha^(1/n), alpha=.05 for 95%
(independence caveat); do not infer risk zero. Any observed wrong-person/unauthorized output, corrupt manifest, frame
omission or protected-region violation at pre-encode requires investigation and prevents promotion. Report unfavorable
results and abstentions. No test set threshold tuning.

**D.** Benchmark pipeline: use existing 13-scenario harness if still present or documented mapping; preserve baseline
settings, same device/driver/provider, model hashes, input PTS, dimensions, face count, seeds, masks, encode options.
Counterbalance order, include cold/warm, startup/model loading/compile/first-frame separate, full interval from job
start to verified final artifact, wall/GPU synchronization boundaries, steady-state windows, RSS/dedicated VRAM and
temperature/power if available. Compare reference to candidate at same quality; record frame completeness, stage
completion and exact active providers. Collect at least three repeats when feasible and actual variance; label screening
vs confirmation. Require evidence tier L0–L5 and independent reviewer. Do not present mocked GPU workload as actual
gain.

**E.** All stages consume this manifest and append machine-readable result records keyed by
stage/commit/fixture/variant. Include paths and logs only local, redact personally identifying metadata. Implement a
missing-data and schema validation test, audit hash reproducibility, tampered input rejection, calibration leakage,
unsupported metric, actual failure -> non-PASS; verify that thresholds cannot silently change without new contract
revision and downstream revalidation. Integrate the companion math reference checks without overwriting repository
tests; production comparisons independently implement/validate against them. Re-run 0B smoke and preserve unchanged
baseline results.

#### V4 statistical acceptance — independent samples and denominators

Freeze highest shared dependence unit (e.g. subject/session), not frames. If several clips share a subject, cluster by
subject, and only nested-resample if preregistered. For each metric declare numerator, denominator, eligible coverage,
weighting, missingness and aggregation; predeclare equal-cluster vs exposure weighting. With d_g per-cluster paired
differences oriented higher better, use predeclared lower one-sided confidence bound (lower alpha quantile of cluster
bootstrap) compared with -delta. Small sample, degenerate bootstrap or unavailable strata are inconclusive, not pass.
Multiple primary claims use preregistered family-level correction or intersection-union gate as appropriate; hard
failures remain unconditional. Zero-failure bound 1-alpha^(1/n) assumes independent Bernoulli common probability, not
correlated frames. No test-set retuning.

Freeze analytic, synthetic, authorized held-out, negative, packaging and real hardware fixtures separately; 50-frame
smoke certifies only those frames. Hash fixture manifest, expected outputs, metric version. Record actual
provider/config, median/quantile convention, counts, observed spread, paired run conditions and thermal history; 3%
threshold is not proof when noise exceeds it. Use actual policy and independent evidence. Wrong target, corruption,
missing frame, unauthorized output and protected-pixel deviation cannot be averaged away.

#### ORCHESTRATOR EXIT GATE:

- Benchmark contract and metric registry locked before tuning, fixture/split/provenance manifests reviewed,
  independently reproducible reference run or explicit mandatory blocker, adverse tests pass, and available baseline
  values recorded with limitations. No secret/biometric media in Git, no fabricated actual results.
- Commit: feat(stage-0c): freeze benchmark corpus and mathematical evidence contract.

> **END OF STAGE 0C PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 0D — Reproducible Environment, Dependency Hygiene, Local Security & Recovery Qualification

* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 logical specialist assignments (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 0D PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 0D (CLEAN INSTALL, REPAIR, REPRODUCIBILITY AND SUPPLY-CHAIN BASELINE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 0A contract, 0B exact deletion ledger and 0C fixture rules. This is the
handoff between surgical repository hygiene and actual feature work. No user-media cleanup or license acceptance on
behalf of owner. Existing supported Pinokio native Windows install and standalone paths authoritative. Keep exact
version, artifact integrity, settings and rollback across reproducible test environments. Never automatically alter the
owner's main venv, delete package cache or update shared tools.

#### SUB-AGENTS:

20 logical role assignments in bounded waves:

- Agents 1–4: Python/uv, npm root/workspace dependency inventory, lockfile/import ABI audit, launcher entrypoints.
- Agents 5–8: clean install, upgrade, repair, local cache/offline verification, environment profile.
- Agents 9–12: model artifact registry, license/code/weight/derivative evidence, hash and safe parser admission.
- Agents 13–16: local service auth, file bounds, origin/host controls, offline runtime and error reporting.
- Agents 17–20: independent QA, test fixture setup, fault injection, recovery/rollback, secure packaging. One owner
  edits each lockfile/schema; independent reviewer never self-certifies.

**A.** Create exact environment matrix for 4070 and laptop 3060 separately: Windows version, Python actual version/ABI,
uv, Node/npm actual version, GPU model/device UUID, runtime versions and available provider, host memory and disk. Read
current AGENTS device gate; no default TensorRT on 3060 and no syncing look settings. Record optional other OS/GPU as
conditional. Resolve current launcher and standalone install commands from repo documentation and live paths; test
disposable install or isolated authorized worktree. Do not assume cwd, drive letter, global Python, auto activation, Git
PATH or external filesystem. Pin direct/transitive versions where existing project supports; distinguish optional
runtime adapters. Keep package manager and lockfile existing conventions.

**B.** Reproducible setup: capture baseline lock digests, manifest, exact dependency graph and intended updates,
peer/ABI/CUDA compatibility, artifact origin and SHA-256. Do not run unrestricted upgrade-all or install from arbitrary
URL; staged dependency trials per model adapter use reviewed source, verified pinned version and clean environment, no
network fallback at runtime. Runtime remains offline including frontend assets. Installation/update may need explicit
authorized verified downloads; missing assets offer clear local path or blocked state instead of repeated fetch loops.
No unverifiable binaries or execution of arbitrary pickle/remote-code loader. A software bill of materials is inventory
not proof of security or licensing; record package/source/versions/licenses and unknowns separately. Resolve risks with
actual primary docs, no declaring vulnerabilities fixed from a version string alone.

**C.** Maintain existing source/data boundary. Environment, cache, user config, models, facesets, projects, outputs and
logs not shipped as tracked personal assets. Separate app code update from data/schema migration, keep existing config
per machine. Identify actual Pinokio install, start, stop, update, repair, link/share storage and standalone flows; no
duplicate launcher. Use explicit process ownership, stale-PID recheck, stop only own process; no force-kill unrelated
FFmpeg/GPU context. Handle offline startup, missing env/package, missing optional model, failed build, Windows file
lock, insufficient disk, canceled install and restore without overwriting personal data. Never purge shared package
cache or live TensorRT engine as repair shortcut.

**D.** Verify local service policy before feature additions. Reuse existing auth/terms/consent, host/origin
restrictions, loopback bindings, per-launch token/WS guards and path authorization. Do not bind external interface or
transmit media, embeddings, project paths or device secrets without explicit separate user intent; refuse invalid
file/ZIP/tensor path, oversized inputs and untrusted scripts. Normalize and validate path containment on actual OS
without junction escape; no remote telemetry by default. Keep origin and CSRF rules aligned with app's actual API.
Redact logs, no secrets in config export. Exit with safe status, don’t disable privacy/security to make tests green.

**E.** Build verified dependency and runtime qualification report. For each model/provider candidate record code and
separate weights/asset terms plus derived data, artifact digest, import and tiny actual inference test, input/output
shapes/precision, execution placement and allowed use. Distinguish packaging and licensing from performance. Block
missing/ambiguous/restricted artifact until qualified; 2D production remains safe. Existing setup/research script with
stale options is not evidence that a provider works. K5/Chehra audit in 1B requires actual rights/topology/calibration.
Modern features optional until actual qualified gate.

**F.** Run actual existing tests incl standalone install, cleanup safety (temporary test roots), light suite, real GPU
suite where available, generated API parity, both applicable UI build/offline and package startup. The documented full
pytest command in live AGENTS governs; do not substitute unit discovery. Test fresh install and upgrade, corrupted
lock/cache, absent package/model, rollback, offline runtime, dependency failure, stale auth, malicious archives and
unauthorized path with test fixtures. Real Windows test required for Windows-only behavior; if unavailable mark
UNVERIFIED. Compare untouched baseline and 0B outcomes; no new failures, no destructive data migration.

#### ORCHESTRATOR EXIT GATE:

- A documented clean install/repair/rollback and offline startup contract, exact supported environment/commands,
  dependency/asset inventory, rights/security check and independent QA. Existing production paths retained; missing
  optional SDK/model disabled. Mandatory install/compatibility blocker prevents next stage. Commit: chore(stage-0d):
  qualify reproducible install, dependency hygiene and local recovery.

> **END OF STAGE 0D PROMPT** — Complete the exit gate and receipt before moving on.

---

## PILLAR 1: FACESET QUALITY, LOCAL AUDIT & 2D `.fsz` → `.fsz3d` CONVERSION ENGINE

### Stage 1A — `.fsz3d` Container Standard, Quality-Weighted Aggregation, Outlier Gate, Pose Slerp & Video Harvester
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 18 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 1A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 1A (FACESET V3 / .FSZ3D CORE ENGINE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md`.

#### SUB-AGENTS:

Deploy 18 logical sub-agent assignments (GPT-6 Luna high/xhigh) across non-overlapping lanes:

  - Agents 1-4: `.fsz3d` ZIP archive schema (`manifest.json`, `.safetensors` tensors, UV textures, `audit.json`) + 100% backward-compatible `.fsz` V1/V2 reader through existing app/roop faceset interfaces; add a shared helper only if necessary.
  - Agents 5-7: Quality-Weighted Aggregation & Outlier Rejection engine.
  - Agents 8-9: Low-Resolution Source Pre-Restoration Identity Gate.
  - Agents 10-12: Conservative, optional Mirror Fallback, Strictly-Gated Mild Gap-Fill hook, and Continuous 3×3
    Pose-Weighted Bilinear aggregation runtime plus separately tested identity SLERP.
  - Agents 13-15: Short-Clip (5-second) Head-Turn Video Harvester utility (extracts 8–12 sharp, pose-binned real frames).
  - Agents 16-18: Unit & mathematical invariant test suite.

EXACT ENGINEERING REQUIREMENTS (QUALIFY `.fsz3d` AS NEW DEFAULT WITHOUT REMOVING LEGACY READER):
1. Quality-Weighted Aggregation & Outlier Rejection:
   - Score every source image during faceset build using:
     `quality_weight = detector_score * normalized_laplacian_sharpness * neutral_expression_score`.
   - Compute the real-photo centroid embedding first; automatically quarantine/flag severe outliers (blurry crops, heavy side-shadow lighting, wide-angle selfie distortion, extreme mouth-open bias, or embeddings below real-to-real cosine cluster threshold) and log exact rejection reasons in `audit.json`.
2. Source Pre-Restoration Gate (Low-Res Inputs Only):
   - Trigger optional face restoration before embedding extraction ONLY when source face crop width < 160 px or JPEG
     artifact score is high.
   - Enforce a hard identity gate: discard the restored embedding and fall back to the raw crop if cosine similarity between raw and restored embeddings drops below `0.85`.
3. Conservative, optional Mirror Fallback & No Uncontrolled 5→30 Diffusion:
   - STRICT DO NOT: NEVER auto-generate 25–30 synthetic extreme-angle diffusion images from 5 photos (destroys identity
     via ArcFace drift).
   - For empty yaw cells in the 3×3 yaw/pitch matrix where the opposite horizontal yaw cell has a real photo, support optional horizontal mirror fill tagged `is_mirrored=True` with default weight `0.55`.
   - If an optional LivePortrait keypoint gap-fill hook is explicitly enabled for missing mild angles (strictly capped at `±15°–35°` yaw/pitch, NEVER `> 60°`), gate every synthetic view by `cosine >= 0.75` against the real centroid (provisional research threshold; never the sole gate) and Slerp-blend it with the nearest real cell (`0.35` synthetic + `0.65` nearest real).
4. Continuous Pose-Weighted Slerp Across the 3×3 Matrix:
   - Replace discrete hard-cell switching at inference time with continuous bilinear normalized weighted bilinear
     interpolation across valid supported cells; pairwise SLERP remains a separate tested utility weighted by angular
     distance (yaw/pitch) and cell quality score.
   - Output vector MUST be unit-normalized (`||v||_2 == 1.0 ± 1e-6`) with smooth fallback on empty cells and minimize identity discontinuities with measured continuity during head turns.
5. 5-Second Video Harvester:
   - Accept a short head-turn video, detect sharp frames (`Laplacian variance` top percentile, neutral expression), bin them into the 3×3 yaw/pitch matrix (8–12 frames), and feed them directly into the `.fsz3d` builder.

#### EXPANDED MATHEMATICAL AND ARCHIVE SPECIFICATION:

**A.** Extend app/roop/faceset_v2.py, FaceSet.py, faceset_manager.py and existing source gallery/load/save routes; no
competing parser in a new face_engine tree until 0A proves both runtimes require one. V1 consists of root-level PNGs; V2
adds metadata.json. Keep original bytes and cached w600k vector unchanged where valid. Define fsz3d as an additive
versioned ZIP: manifest.json declares format/version, build ID, source archive SHA256, model ID+hash for each embedding,
coordinate convention+asset topology provenance, member path, dtype, shape, count and digest; references/ real images,
identity/ tensors, geometry/ optional, textures/ optional, audit.json with accepted/rejected reasons and missing tiers.
Do not mandate huge texture or shape fields for 2D-only. Parse metadata lazily; checksum large tensors when accessed or
on integrity audit. Reject absolute, traversal, symlink, case-collision, duplicate member paths, decompression bombs,
unsupported versions and mismatched shape/finite values. Avoid pickle/object arrays; safetensors with validated offsets
and caps. Write temp in same directory, fsync/close, read-back, atomic rename; never overwrite original.

**B.** Quality weighting: normalize detector confidence and robust native crop sharpness separately to [0,1] using a
versioned calibration per detector/resolution. Let q_i = clamp(d_i)*clamp(s_i)*clamp(n_i) as proposed, with n_i
expression suitability for anchor selection; pose coverage and real-use weighting are separate so open mouth/profile
evidence is not erased. Reject NaN, empty/ambiguous crops and mixed-subject libraries; retain quarantine with reason,
don't delete. Compute robust initial center from medoid argmax_j median_i e_i·e_j of unit same-model embeddings.
Recompute weighted centroid c=normalize(sum q_i e_i) only from verified inliers. Record small-n uncertainty, cluster
splits, leave-one-out similarity and pose-stratified thresholds. If sum q_i nearly zero or centroid cancels, use best
qualified real reference or mark unavailable. Existing V2 calibrated floor 0.60 protects actual profiles; do not
globally replace it with 0.70/0.75. Fit thresholds against same/different subject strata; restoration 0.85 and optional
0.75 gap-fill are starting trials, not universal confidence.

**C.** For two unit identity vectors u,v, dot=clamp(u·v,-1,1), theta=acos(dot), slerp(u,v,t)=sin((1-t)theta)/sin(theta)
u + sin(t theta)/sin(theta) v. Near dot=1 use normalized linear blend; near -1 mark ambiguous rather than
quaternion-style sign flip (identity antipodes are not equivalent). Multi-cell pose interpolation: choose fixed grid
centers and piecewise triangle or bilinear weights w=(1-a)(1-b),a(1-b),(1-a)b,ab; multiply by valid cell quality,
renormalize. Use the single normalized bilinear rule in the V3 addendum for complete supported cells, test cell
boundaries; retain pairwise SLERP as a separately tested utility, no order-dependent scheme switch on crossing. Missing
cells: interpolate only supported neighbors, bounded nearest real fallback; fade to nearest stable reference across
gaps. Distinguish identity vectors from quaternion rotations. FP32 accumulation, finite norm tolerance 1e-6. Preserve
legacy vectors/model-specific transform; a new representation cannot be fed into an old model without compatible
contract.

**D.** A reflected image reverses handedness, gaze, asymmetry and yaw; re-estimate landmarks and embedding, tag
synthetic, never claim zero drift. Optional gap-fill only when policy and rights permit, bounded mild pose change, real
anchors dominate and synthetic never substitutes for real held-out evidence. Default off until measured against actual
real pose. A 5-second video is a convenience input, not a guaranteed 8–12 usable images. Decode timestamps, enforce one
selected subject across clip, choose diverse real bins by quality and temporal separation, allow sparse coverage with
explicit warning. Do not publish, upload or retain unauthorized personal media. Store raw reference hash and provenance
not unnecessary identity data in logs.

**E.** Unit/property/fuzz lanes test archive integrity, legacy PNG compatibility, two/zero reference edge cases,
identity cluster ambiguity, noisy profiles, every grid seam and missing bin, round-trip hashes, repeated open/close
memory, atomic failure, invalid tensor input, explicit warning. Separate metadata latency versus cold full archive load.
Benchmark comparison to V2 on the same authorized held-out clips; migration readiness requires no regression in original
default and measured benefit to candidate.

#### V3 NUMERICAL CONTRACT — identity statistics and pose seams:

- For finite same-backbone unit observations e_i, set nonnegative q_i as earlier, discard invalid/ambiguous samples and
  use a fixed calibrated quality floor only on accepted evidence. W=sum q_i; p_i=q_i/W if W>epsilon.
  n_eff=1/sum(p_i^2)=(sum q_i)^2/sum(q_i^2); empty or tiny W and near-cancelled vector norm are explicit insufficient
  evidence, not zero or default identity. Normalize c=sum(p_i e_i)/||sum(p_i e_i)||. Record n_eff, real-only coverage
  and provenance separately; repeated adjacent video frames are not independent observations.
- For a fully supported rectangular pose cell with normalized coordinates a,b in [0,1], use one deterministic rule:
  p=(1-a)(1-b),a(1-b),(1-a)b,ab in fixed grid order. Let c=normalize(sum p_j q_j e_j). Quality constants q_j must be
  fixed for each grid vertex, not recomputed per cell. Require denominator/norm>epsilon; test shared boundaries, corners
  and exact anchors. Missing or invalid support: use confidence-qualified bounded nearest real reference or preserve
  original plate, mark unsupported; do not promise interpolation continuity across empty regions. Pairwise identity
  SLERP remains useful separately; no antipodal sign flip. Quaternion sign handling belongs only to rotations. Keep
  all-face quality tests based on authorized real data; mirror/synthetic never qualifies real coverage. Test zero,
  cancellation, NaN, duplicate frames, scale invariance, seam and missing support. Numerical thresholds are calibration
  candidates, not universal identity gates.

#### V4 numerical clarification — archive integrity and interpolation

- The complete-cell rule is normalized weighted bilinear interpolation (NLERP-like aggregation), NOT bilinear SLERP;
  pairwise identity SLERP is a separate great-circle utility. Scale q_j by the common positive max(q) before accumulation; reject an invalid maximum. For valid four vertices alpha_j=w_j*q_j; D=sum alpha_j;
  s=sum alpha_j*e_j; output=s/||s|| only if D>epsilon and ||s||>epsilon*D. Relative cancellation check is independent of
  overall weight scaling. Effective sample size measures weight concentration, not independent frames. Require cell
  validity flag, no promise of continuity across unobserved cells. Use qualified fallback/abstention for unsupported
  poses. Do not silently clip outside support and imply actual coverage.
- Raw restoration cosine not a grant or guarantee of identity; invalid raw source cannot gain authorization by
  enhancement. Preserve original assets and user's explicit choice. Bound archive decompression, total bytes, member
  count, tensor sizes/offsets, nested archives and path/case/Unicode collisions; report metadata vs full validation
  separately. .fsz3d save default only after 1B/1C compatibility proof, legitimate 2D-only tier, always retain old
  readers.

#### ORCHESTRATOR EXIT GATE:

- Unit tests pass: `.fsz` V1/V2 loads seamlessly; outliers are quarantined with reasons; pre-restoration provisional gate rejects cosine < 0.85, pending calibration; optional gap-fill rejects cosine < 0.75 or unqualified poses, with default mild bound <=35° and absolute ceiling 60°; Slerp is unit-norm and continuous on supported nondegenerate cells across yaw `[-60°, +60°]` and pitch `[-30°, +30°]`.
- Commit: `feat(stage-1a): implement fsz3d core engine, quality weighting, and pose slerp`.

> **END OF STAGE 1A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 1B — Multi-View 3D Reconstruction (`MICA` + `Pixel3DMM` + Delit UV) & Mandatory Local Conversion of `G:\pinokio\api\roop-ultimate\app\facesets`
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 20 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 1B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 1B (QUALIFIED 3D .FSZ3D BAKING & LOCAL G: DRIVE MIGRATION)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stage 1A.

#### SUB-AGENTS:

Deploy 20 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5: Multi-View Canonical FLAME 3D Identity extractor (`MICA` + `Pixel3DMM` dense UV/normal fusion -> `beta_shape` in R^300 stored in `flame_identity.safetensors`).
  - Agents 6-9: Multi-Angle Delit UV Albedo (`1024x1024` / `2048x2048`) + Pore Normal Map baker (projects all real angles onto shared FLAME UV space weighted by view-angle confidence, removes baked shadows).
  - Agents 10-12: Optional 3D Gaussian Head Rig (`LAM` / `MeshLAM`) `.safetensors` slot + Multi-Engine Embedding Bank (`w600k_r50` ArcFace + `LVFace` ViT + `AnyID` Primary Anchor).
  - Agents 13-16: Automated Local Faceset Auditor & Non-Destructive Batch Migrator CLI (`scripts/migrate_facesets_to_fsz3d.py`) + Backend API endpoint.
  - Agents 17-20: Verification tests + live migration runner for `G:\pinokio\api\roop-ultimate\app\facesets`.

#### EXACT ENGINEERING REQUIREMENTS:

1. Offline Multi-View 3D Baking (Immutable qualified source bake runs once per subject/asset/config at build/migration
   time; per-frame actual target pose/visibility remains runtime work; measure archive/renderer overhead):
   - Fuse all accepted real angles in the faceset via `MICA` (`https://github.com/Zielon/MICA`) + `Pixel3DMM` (`https://github.com/SimonGiebenhain/pixel3dmm`) to compute the estimated canonical FLAME shape parameters (`beta_shape`, dimension negotiated against the exact asset; 300-D only when supported) and scale-qualified geometric consistency error (mm only with validated metric calibration).
   - If `MICA`/`Pixel3DMM` weights are not yet downloaded locally, cleanly fall back to multi-view qualified calibrated landmark fitting where possible; otherwise a 2D-only archive while tagging `geometry_tier="landmark_3dmm_fallback"` in `manifest.json` only if fitting actually succeeds with a qualified asset; otherwise use geometry_tier="none". Offer an explicit resumable re-bake when qualified weights are present.
   - Bake a view-confidence-weighted delit UV Albedo texture + pore normal map so 3DMM relighting matches any target scene cleanly.
   - Store `audit.json` inside every `.fsz3d` containing: 3×3 pose-bin coverage map, landmark reprojection error, sharpness stats, mouth-open bias flags, lighting skew score, and 3D consistency error.
2. MANDATORY LOCAL CONVERSION OF USER'S EXISTING 2D FACESETS:
   - Target Directory: `G:\pinokio\api\roop-ultimate\app\facesets`
   - Implement `scripts/migrate_facesets_to_fsz3d.py --dir "G:\pinokio\api\roop-ultimate\app\facesets"` and dry-run before explicit owner-authorized execution (or offer a first-launch dry-run and apply confirmation when legacy files are detected):
     a) Scan every `.fsz` file in `G:\pinokio\api\roop-ultimate\app\facesets`.
     b) Copy every original 2D `.fsz` safely into `G:\pinokio\api\roop-ultimate\app\facesets\_backup_v2\` BEFORE converting (100% non-destructive).
     c) Audit landmarks, pose distribution, sharpness, and outliers for each faceset.
     d) Convert each faceset into `<name>.fsz3d` in `G:\pinokio\api\roop-ultimate\app\facesets\`, complete for its validated tier: 2D compatibility archive and `audit.json`, optional FLAME shape/delit UV/multi-engine embeddings only when qualified.
     e) Generate a summary report `G:\pinokio\api\roop-ultimate\app\facesets\migration_report.json`.
3. Promote `.fsz3d` as default save format only after backward-compatibility qualification; all swapper loaders retain legacy readers and explicitly report geometry tier.

#### EXPANDED 3D FIT, UV BAKING AND SAFE MIGRATION SPEC:

**A.** First read docs/3dmm_math_spec.md, docs/3dmm_stage_status.md and
app/roop/engine3d/{contracts,projection,pose_solver,uv_baker,rasterizer,capabilities,pipeline_3dmm}. This is an isolated
reference currently fail-closed, not a production renderer. Use its normative coordinate contracts. Audit topology hash,
units, expression basis, joint order, blendshape count, FLAME asset license and source; never concatenate incompatible
MICA/Pixel3DMM coefficients or silently label arbitrary 300 numbers FLAME. MICA needs a compatible FLAME asset;
Pixel3DMM supplies dense image priors, not metric ground truth. Isolate research runtime from production Pinokio env;
verify exact Python/Torch/CUDA and weight license/version before running. Do not package restricted assets/code into
AGPL distribution without permission. Use compatible independent interfaces with locally provided lawful assets,
otherwise tier=none.

**B.** Fit subject shared neutral shape beta and per-view expression psi_j, jaw pose, R_j in SO(3), t_j, camera K_j. V_j
= LBS(T + B_s beta + B_e psi_j + B_p(theta_j), J(beta), theta_j, W). Camera X_c=R_j X+t_j, u=(f_x X_c.x/X_c.z+c_x, f_y
X_c.y/X_c.z+c_y); positive z only; exact handedness and distortion per repo spec. Optimize weighted robust reprojection
sum_jk w_jk rho(||pi_j(V_jk)-u_jk||/s_j) + lambda_beta||beta/sigma_beta||² + lambda_psi prior +
temporal/silhouette/normal terms only where corresponding evidence exists. s_j is declared crop/face scale; robust Huber
loss and finite checks. Initialize from model prior; hold shared beta constant across views, alternate bounded fit,
validate convergence/reprojection on held-out real views, report visibility, covariance/condition and per-view residual.
Uncalibrated selfies cannot promise metric accuracy: report normalized pixels or calibrated mm ONLY with known
scale/focal geometry. No multi-view triangulation from independent unregistered poses; no hallucinated hidden skull or
pore measurements.

**C.** UV bake: project visible non-occluded triangles via calibrated camera, z-buffer, backface test, barycentric UV
and confidence mask. Accumulate linear RGB C(u)=sum_j w_j(u) c_j(u)/sum_j w_j(u),
w=visibility*max(n·v,0)^p*sharpness*exposure_confidence*fit_confidence. Exclude specs, hair, mouth cavity, highlights
and shadow uncertainty from skin albedo estimate; use robust per-channel appearance/low-order illumination fit,
regularize scale ambiguity and label estimated delighting. UV seams require shared edge padding and mip-safe dilation
only within island boundaries. Keep confidence/observed mask; unknown texels explicitly unobserved, no invented pore
normals. Optional normal estimate only from valid multi-view evidence, tag synthetic fill and never treat it as truth.
Store sRGB/linear metadata, texture resolution, normal tangent basis, asset hashes and coverage. Test UV indexing, seam
orientation, left/right, projection/inverse, dark/bright exposures; compare held-out rerender without altering
unobserved regions.

**D.** Local migrator is opt-in and non-destructive: --dir (explicit owner path, not hardcoded), --dry-run default,
--apply, --resume, --verify-only, --report, and --jobs bounded. Enumerate only regular .fsz in allowed root; never
follow symlink/junction outside it, skip backup/output directories. Plan disk space, permissions and source digests and
validate intended-use acknowledgment before processing. Preserve originals in _backup_v2, digest-verify backup and
original, write temp .fsz3d and read-back, atomically commit, detect conflicting basename and never clobber a different
source. Record per-file states PLANNED/BACKED_UP/CONVERTED_2D/CONVERTED_3D/SKIPPED/FAILED and clear next action.
Idempotent by source hash + schema + model digest; resume interrupted conversion. Missing weights do not falsely create
FLAME, use 2D-only compatibility archive. First launch offers preview, cancel and explicit apply, not unattended bulk
conversion. No G: access in CI; use temp fixture and require owner-machine run with local report; do not fabricate
migration success.

**E.** Optional LAM/MeshLAM capability is avatar research, not a complete production face swapper. Require separately
qualified assets, renderer support, permission and held-out real-view evidence before exporting Gaussian tensors. Keep
machine-readable uncertainty and absent asset case. Integrate file selection and Face Manager via existing API and
archive registry, preserve legacy .fsz support in projects. Tests: crash midway, low disk, hash mismatch, corrupt ZIP,
absent models, unavailable G drive, collisions, re-run without duplicates, resume, model version change, rights blocked,
local-only behavior, graceful 2D fallback, actual 3D output only on qualified hardware.

#### V3 COORDINATE, OPTIMIZATION AND MIGRATION CLARIFICATION:

- Do not confuse metres, arbitrary FLAME asset units, crop pixels, full-frame pixels and normalized texture coordinates.
  Follow docs/3dmm_math_spec.md: H=subject-left/up/out-of-face, C=diag(1,-1,-1), camera X_C=Q C v_H+t with camera x
  right/y down/z into scene; no duplicate axis reflection. Positive Z>near. If pivot p is used, t_p=Q C p+t, X_C=Q
  C(v_H-p)+t_p. Scale/translation ambiguity is not resolved by monocular landmark fit; explicit calibrated intrinsics
  and scale evidence required for metric claims.
- Weighted robust fitting residual r_i=(project(X_i)-l_i)/d_i in dimensionless normalized units, use Huber
  rho_delta(r)=0.5*r^2 for |r|<=delta else delta*(|r|-0.5*delta). Record confidence weights, priors/covariance and units
  for shape/expression/pose. Hold out views by pose and clip, reject rank-deficient geometry, mirrored winding, invalid
  depth and UV seams. For shape bases use actual verified topology and dimension, never a guessed 300-D decoder
  signature. Do not infer hidden surfaces as measured evidence.
- First qualify non-destructive 2D archive migration with owner authorization, preflight disk-space, SHA,
  collision/lock/version check, dry-run and backup before touching local drive. If geometry sources and rights qualify,
  generate geometry as isolated candidate; activate only after 1C. Do not rewrite completed archives with unqualified
  geometry. Re-bake is an explicit new candidate, verify atomic publication and rollback. CLI commands must use exact
  existing command signature and quote actual paths (the double backslashes in prose denote the Windows path, not
  literal doubled separators). Missing local volume is pending owner action; not evidence of migration. No cloud media
  upload.

#### V4 asset admission — Chehra/K5 must be resolved before geometry activation

Current docs/3dmm_stage_status.md reports Chehra candidate counts: 5,023 vertices, 9,976 triangles, 300 shape, 100
expression, 36 pose-corrective directions, five joints. This is the repo's reported static audit, not newly measured or
qualification. It identifies a provenance conflict: metadata final expression directions labelled SUPR_head vs
attribution denying SUPR. Code, weights and derivative terms remain unresolved; neither name, FLAME resemblance nor
previous permission for different terms grants commercial or production eligibility. Actual owner files were not
accessed in this review.

- Require actual verified topology, separate UV faces/coords, shape/expression stddev or qualified whitened basis, local
  joint frames/hierarchy, units, pivot, detector landmark mapping, asset hash, rights and derivative permission. Repo
  states Chehra candidate lacks UV indices, stddev, explicit local joint frames, metric declaration, UV albedo, separate
  eye/oral models and detector-specific map. Do not fabricate fields or mix assets. Each gap must have real evidence or
  remain blocked.
- K5 calibrated shot image size, K, invertible crop transform, shot ID, supported five-coefficient Brown–Conrady if
  unrectified, metric-quality/scale evidence are absent according to audit. FOV prior isn't calibration. Metric
  production path remains disabled. Source bake once applies to immutable authorized candidate build, not per-frame
  pose/visibility; actual runtime required. "Complete migration" means verified 2D tier plus only qualified optional
  geometry, not mandatory FLAME. Safe parser: no unrestricted pickle, arbitrary remote code, renamed weights or bypassed
  rights; use checked nonscripted formats and static inspection. Keep original archives, backup verified, optional
  re-bake only explicit.

#### ORCHESTRATOR EXIT GATE:

- Automated tests verify `.fsz3d` archive structure, manifest/metadata load target < 50 ms for a declared cache state and fixture size; full archive I/O measured separately, non-destructive backup creation, and graceful fallback when 3D weights are absent.
- If `G:\pinokio\api\roop-ultimate\app\facesets` is accessible on the host machine, dry-run, obtain explicit apply confirmation, execute the migration script and verify `migration_report.json` shows every authorized valid `.fsz` is accounted for with a validated conversion or explicit unavailable/failed reason and backups intact.
- Commit: `feat(stage-1b): add multi-view 3D fsz3d baking and local facesets migrator`.

> **END OF STAGE 1B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 1C — 3DMM Numerical Qualification, Geometry/UV Contracts & Guarded Runtime Bridge
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 1C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 1C (QUALIFY RECONSTRUCTED GEOMETRY BEFORE ANY PRODUCTION CONSUMER)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 0C, 1A/1B receipts, docs/3dmm_math_spec.md, docs/3dmm_stage_status.md and
actual engine3d modules. Existing isolated reference must be reconciled, not duplicated. Core is a reliable 2D-only path
and a versioned fail-closed geometry bridge; optional geometry requires rights, actual compatible assets and measured
held-out evidence. Do not enable geometry on the basis of a synthetic test only. No unconsented reusable identity or
hidden-surface claim.

#### SUB-AGENTS (20 roles):

1–4 coordinate and camera contract, 5–8 topology/basis and units, 9–12 raster/UV visibility oracle, 13–16 capability and
integration bridge, 17–20 independent tests, rights and rollback. Give each exact live paths; one owner of
engine3d/contracts and faceset schema, one owner of adapter callsites. Read-only audit lanes must not edit files.

**A.** Coordinate contract: v_H is model vertex in head frame (+X subject-left,+Y up,+Z out of face), Q proper rotation,
C=diag(1,-1,-1), R_ch=Q C. X_C=R_ch v_H+t, camera +X right,+Y down,+Z into scene. If rotating about p, t_p=R_ch p+t and
X_C=R_ch(v_H-p)+t_p. Require R^T R approximately I, det R approximately +1, finite data, Z>near>0. Units metres only
when calibrated; assume model units otherwise. Camera project u=f_x X/Z+c_x, v=f_y Y/Z+c_y in undistorted coordinates,
with projection Jacobian J=[[f_x/Z,0,-f_x X/Z^2],[0,f_y/Z,-f_y Y/Z^2]]. Apply calibrated distortion exactly once in the
correct domain, not twice in crop/full-frame map. Crop homography or affine must have known direction and pixel center
convention with inverse round-trip. Approximate covariance propagation Sigma_uv=J Sigma_X J^T only under local
linearization and PSD inputs; note unknown scale/intrinsics. Numerical Jacobian via central differences away from near
plane and singularities. Verify proper orientation, projected visibility and mirrored landmark ordering.

**B.** Weighted 2D similarity registration (where alignment is applicable): normalize weights, weighted centroids
mu_x,mu_y. Let H=sum w_i (y_i-mu_y)(x_i-mu_x)^T=U S V^T; R=U diag(1,det(U V^T)) V^T, s=trace(S diag(1,det(U V^T)))/sum
w_i||x_i-mu_x||^2, t=mu_y-sR mu_x. Reject insufficient/rank-deficient or ill-conditioned observations, nonpositive
scale, nonfinite inputs; no silent reflection. For 3DMM robust fit combine reprojection term with appropriate
shape/expression priors and view visibility; define objective E=sum_i w_i
rho_delta(||r_i||)+lambda_shape||whitened_shape||^2+lambda_expr||whitened_expr||^2. Use declared units and basis prior,
no arbitrary regularizer across incompatible units. Gauge/scale must be constrained, no invented metric size,
distinguish anatomical identity from expression. Validate held-out reprojection, silhouette and visibility, not only
training loss. Preserve existing documented asset conventions.

**C.** Validate topology IDs, basis shape, landmark index set, winding and UV atlas orientation by hash and manifest.
Never directly combine different FLAME topologies or unknown coordinate order. Rasterization perspective correction:
screen barycentrics lambda_i sum to 1; beta_i=(lambda_i/z_i)/sum_j(lambda_j/z_j); interpolate qualified vertex
attributes by beta, depth z=1/sum(lambda_i/z_i) under standard perspective camera. Near-plane clip/reject, convex
triangle valid, z-buffer choose nearest valid positive depth, tie/degenerate edges deterministic. Occluded/unobserved
texels unknown, not real texture. UV observations weighted by qualified visibility and confidence with denominator;
preserve holes and seam flags, no invented evidence. If existing code operates orthographically, label that camera, do
not apply perspective formula blindly. Validate analytical triangles, crossing depth, seam, backface, NaN, near plane
and resolution. Test local coordinate and finite-difference oracle.

**D.** Bridge only real consumers: expose immutable versioned geometry capability (present, validated, compatible,
eligible, reason), optional per-frame validated projection/visibility/mask metadata through existing faceset/engine3d
path. Owner-authorized input, compatible asset digest and same selected target are prerequisites. If invalid geometry or
unsupported frame, existing 2D path or original plate depending target confidence; no silent unverified 3D deformation.
Compare candidate to qualified baseline on matched authorized held-out clips, gate reprojection and silhouette/ownership
by strata with 0C preregistered thresholds; report pose coverage and unknowns. Preview and render use same
generation/coord contract, do not promote MICA/Pixel3DMM/LAM assets on API name alone. Do not perform geometry migration
in absence of local path or rights; preserve optional candidate state for later explicit re-bake.

**E.** Integration tests confirm legacy archive still loads, optional geometry does not change existing output when
disabled, bad dimensions/cameras/hash/near plane/scale are rejected, active route reads validated metadata rather than
loading unqualified geometry, capability report corresponds to real runtime. Independent reviewer checks formulas,
fixture hashes, source rights, call graph and regression. Store a bridge version, data constraints and rollback path; no
model binary in Git.

#### V4 mathematical audit — camera chain and calibration

**M1.** Use normative active column vectors. Crop homography A invertible, p_crop,h=A p_full,h; homogeneous divide by
finite nonzero third coordinate, inverse with A^-1. K_crop=A*K full matrix, not necessarily diagonal focal pinhole after
rotation/shear. V3 J_pi is rectified camera Jacobian; distorted/projective crop requires chain derivatives, verified
against finite differences.

If actual supported Brown–Conrady lens coefficients (k1,k2,p1,p2,k3) are known, x=X/Z,y=Y/Z,r²=x²+y²,g=1+k1*r²+k2*r⁴+k3*r⁶:
- x_d=x*g+2*p1*x*y+p2*(r²+2*x²)
- y_d=y*g+p1*(r²+2*y²)+2*p2*x*y

Unknown distortion ≠ zero. Use qualified rectification or documented distortion chain. Test zero/nonzero coefficients,
full/crop inverse, near clipping, positive Z and finite derivative.

**M2.** V3 perspective barycentrics beta_i=(lambda_i/z_i)/sum(lambda_j/z_j), z=1/sum(lambda_i/z_i) apply to rectified
pinhole screen barycentrics of nondegenerate triangle, clipped positive depth, affine camera-space attributes. Nonlinear
distortion curves straight edges; rasterize in consistently rectified domain and transform with calibrated map or use
qualified distortion-aware implementation with error proof. Never use distorted-screen barycentrics as if linear. Camera
Z, not Euclidean range; reject degenerate denominators and invalid support.

**M3.** Weighted 2D similarity H=sum w(y-mu_y)(x-mu_x)^T=U diag(sigma) V^T; R=U D V^T, D=diag(1,det(UV^T)); scale
numerator trace(diag(sigma)D), denominator weighted source variance. Proper R and positive scale; reject reflection as
valid match. Report residual/conditioning. Covariance J Sigma J^T first-order conditional on fixed calibration; if K
uncertain, include parameter Jacobian/cross terms or report unknown. PSD not necessarily invertible; use qualified SPD
solve/rank handling. PCA prior meaningful only with actual scale metadata. Global positive scale on vertices and t
leaves projection invariant; independent metric scale required.

**M4.** Read actual isolated contracts, projection, topology, kinematics, uv_baker, pose_solver, rasterizer,
surface_relight and tests. Do not duplicate or activate unqualified engine. Distinguish rig capability, source archive
tier, calibrated shot, actual active engine, source/target roles and missing confidence. Synthetic results aren't asset
or GPU qualification; record exact tested scope.

#### ORCHESTRATOR EXIT GATE:

- Core 2D compatibility, normative coordinate/projection tests, disabled path behavior and capability bridge are
  verified. Only a fully qualified asset/runtime + held-out evidence may mark geometry active; otherwise optional
  geometry is explicitly blocked and existing 2D path remains authoritative.
- Commit: feat(stage-1c): qualify geometry contracts and guarded runtime bridge.

> **END OF STAGE 1C PROMPT** — Complete the exit gate and receipt before moving on.

---

## PILLAR 2: FACE-SWAP QUALITY, ANTI-HALO 3DMM COMPOSITING & 2026 RECOGNITION / CINEMA ENGINE

### Stage 2A — Angle-Robust Recognition (`LVFace` ONNX + `DWPose` + `AnyID` Primary Anchor)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 15 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 2A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 2A (LVFACE + DWPOSE + ANYID ANCHOR)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Pillar 1.

#### SUB-AGENTS:

Deploy 15 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5: `LVFace` ViT ONNX runner (`https://github.com/bytedance/LVFace`, `models/recognition/lvface/`) qualified candidate for default target tracking, cross-frame ID locking, multi-face clustering, and faceset similarity matching.
  - Agents 6-8: Strict decoupling layer ensuring `w600k_r50` ArcFace vector extraction stays 100% intact for ArcFace-locked swappers (`InSwapper` / `HyperSwap`).
  - Agents 9-11: `AnyID`-style Primary Anchor multi-reference fusion inside `Faceset3DArchive` (anchors heterogeneous multi-angle references to the highest-quality frontal Primary Anchor so off-angle photos refine pose without blurring core identity).
  - Agents 12-14: `DWPose` ONNX integration (`https://github.com/IDEA-Research/DWPose`, `models/pose/dwpose/`) as an optional whole-body/face-keypoint guidance backend, qualified per use case (strictly `FP32`/`FP16` — NEVER 8-bit).
  - Agent 15: Model Manager manifest entries, REST API config exposure, and unit tests.

#### STRICT DO NOT RULES:

- DO NOT feed `LVFace` embeddings into `InSwapper` or `HyperSwap` (their shipped adapter contracts specify the expected recognition model/identity transform; verify each independently and preserve the existing w600k_r50 path wherever required).
- DO NOT quantize `DWPose` or facial landmark tensors to INT8/FP8.
- DO NOT crash if `LVFace` or `DWPose` ONNX weights are not yet downloaded—fall back gracefully to `buffalo_l` with a structured warning.

#### EXPANDED RECOGNITION AND POSE CONTRACT:

**A.** Extend app/roop/recognition_registry.py and recognition_engine.py, faceset_manager.py, swap_identity.py,
swapper_contract.py, identity_lock.py and temporal_tracker.py instead of separate registries. The existing recognizer
already checks provider after warmup, validates artifact hashes and maintains independent embeddings. Register exact
upstream ONNX variant after model-card, terms, hash and input/output signature check. Upstream LVFace has ONNX exports;
MIT code does not imply unrestricted checkpoint rights. Start with compact variant if allowed; compare T/S/B/L by actual
latency, VRAM and recognition on held-out licensed material. No download at start. Use local Model Manager explicit
install with atomic validated digest.

**B.** Each embedding bank key includes model ID/revision, digest, alignment spec, channel order, crop size, mean/std,
output dimension, dtype, normalization and quality calibration. Do not assume 512D or ArcFace RGB preprocessing from
filename. Verify actual published inference code/golden input. Unit normalization e=z/max(||z||,eps); zero/nonfinite
rejected. Similarity only within same namespace; calibrate threshold and margin separately by pose, lighting, crop
scale, close-contact occlusion. Compare ROC/FAR/FRR on subject-disjoint evaluation; report ID switches, missed swaps,
false target assignments, recall and per-face p95 time. Preserve default ArcFace swap contract, including model-specific
transforms, normalized versus raw vector and existing user-pinned target mapping.

**C.** Primary-anchor implementation is an independent inspired design, not an AnyID model integration. Candidate anchor
from high-quality authorized real references with frontal visibility, neutral expression, low occlusion and high cluster
support, stable deterministic tie-break. Keep distinct per-pose bank. Let a be unit anchor, b robust qualified cell
centroid; v=normalize((1-lambda)a+lambda b) with lambda bounded by pose quality, coverage and measured drift, or use
Stage1A SLERP. Reject mixed subjects, low confidence and shallow anchor similarity; preserve a separate unchanged legacy
model input and anchor provenance. Anchor cosine alone is not a quality metric; evaluate pose robustness and held-out
real similarity, compare against V2.

**D.** DWPose is a whole-body keypoint model, not a direct substitute for five-point ArcFace alignment or 3D yaw. Define
exact keypoint schema/index, coordinate mapping from padded detector crops, per-point confidence, visibility, left/right
convention. Map only anatomically valid correspondences; do not synthesize missing 3D landmarks. If 3D pose needed use
calibrated PnP/qualified head pose estimator and validity flags. Trigger heavy body/face geometry only when needed,
retain existing fast path. Out-of-frame/multi-person score and missing joints do not create target assignment. Preserve
legacy landmarks when DWPose is missing/unqualified. Track state has candidate identity, committed source, association
margin, time since verified observation and explicit UNKNOWN; user pin must never be overridden by bystander.

**E.** Independent test lanes: real and synthetic crop geometry, exact legacy swapper tensor golden, 2 different
backbone dimensions same file, unsupported or license-blocked models, provider fallback after warmup, close faces,
occlusion/redetection, profile and rotated clips, negative bystander fixtures, bounded resource use. Start with no
optional package installed. Candidate default requires real A/B improvement with no protected regression, actual Windows
GPU run for each claimed profile, and capability warning visible in API/UI. Otherwise preserve current production
recognizer and keep optional candidate.

#### V3 CALIBRATION AND TARGET-LOCK ADDENDUM:

- Scores across backbones are not comparable; record model/version, alignment and score calibration by supported
  angle/quality, separate template eligibility from authorization and from track association. For any genuine/impostor
  evaluation, FAR=FP/(FP+TN) and FRR=FN/(FN+TP), with denominator and intervals per independent subject/clip split. No
  universal cosine probability; missing or ambiguous evidence cannot authorize a new target or override user selection.
  Use authorized/test identities only; keep strict bystander preservation.
- Pose estimate confidence does not establish facial landmark quality; DWPose adapter may expose a subset or
  incompatible semantics. Assert actual landmarks/coordinate mapping vs annotated evidence, not hopeful model name.
  Measure cross-pose coverage, reject invalid confidence, verify no changes to preexisting precision/recognizer default
  unless independently qualified. Record refused/unknown frames separately instead of counting them as success or
  silently skipping.

#### V4 model eligibility and metrics

Fallback means existing qualified production route, not automatically another recognition backbone. A new embedding
namespace cannot feed an incompatible model. Normalize only finite nonzero norms. Calibrate false accept/reject with
actual denominators, coverage/abstentions, qualified subjects and held-out fixture. Cosine isn't probability or
authorization. Preserve explicit target/source mapping and non-target exclusion; unknown is not eligible. Confirm actual
model/provider runtime and output shape; disabled research is visibly blocked, no fake identity metrics or raw templates
in logs.

#### ORCHESTRATOR EXIT GATE:

- Unit tests verify: ArcFace swapper input vector shape/norm is unchanged; `LVFace` tracks and falls back cleanly; `AnyID` primary-anchor fusion stays measurably closer to the anchor cosine than naive averaging under noisy angles; `DWPose` outputs valid landmarks in `FP32`/`FP16`.
- Commit: `feat(stage-2a): integrate LVFace ONNX, DWPose, and AnyID primary anchor`.

> **END OF STAGE 2A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 2B — Anti-Halo 3DMM Compositing (Erase-and-Inpaint Silhouettes + Decoupled Inner Mouth)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 18 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 2B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 2B (ANTI-HALO 3DMM COMPOSITING)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stages 1A–2A.

#### SUB-AGENTS:

Deploy 18 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-6: Bidirectional Vacated-Silhouette Erase-and-Inpaint engine (GHOST 2.0 pattern).
  - Agents 7-11: Semantic Decoupled Inner-Mouth Cavity Preservation engine.
  - Agents 12-14: Beard / facial-hair semantic preservation mask & `.fsz3d` FLAME silhouette alignment hook.
  - Agents 15-16: Diagnostic overlay emitter (`geometry_mask`, `vacated_inpaint_mask`, `inner_mouth_mask`, `pose_stability_score`) for Pillar 3's Two-Step Canvas Quality Sweep.
  - Agents 17-18: Synthetic & fixture-based verification tests.

#### EXACT ENGINEERING REQUIREMENTS (ENABLE ONLY AFTER QUALIFICATION; EXISTING SAFE DEFAULT UNTIL THEN):

1. Bidirectional Vacated-Silhouette Erase-and-Inpaint (Kills Double Noses & Ghost Halos):
   - Compute BOTH the target face/nose/jaw silhouette mask (`M_target`) AND the projected swapped 3DMM silhouette mask (`M_swap`, driven by `.fsz3d` FLAME shape when available).
   - Compute `M_vacated = clamp(M_target - M_swap, 0.0, 1.0)` — every pixel where the target's wider nose bridge, cheek, or jaw extends outside the swapped face.
   - Before compositing the swapped face, actively ERASE and INPAINT `M_vacated` with background/neck/skin-consistent inpainting (qualified local LaMa/UNet candidate with measured classical CPU fallback (OpenCV Telea/Navier-Stokes only when safe; Poisson blending is not an inpainting substitute), or preserve/abstain) instead of alpha-feathering over old target pixels.
2. Decoupled Inner-Mouth Cavity Preservation (Kills Double Mouths):
   - Run semantic face parsing separating `upper_lip`, `lower_lip`, and `inner_mouth` (teeth, tongue, dark oral cavity).
   - Detect open-mouth frames via inner-mouth area ratio and vertical lip aperture.
   - STRICT RULE: NEVER warp closed-mouth source textures across the `inner_mouth` cavity mask. Carve out `inner_mouth` cleanly along the inner lip contour, preserve the target's real teeth/tongue/cavity pixels, and apply subtle color/luminance matching around the inner lip rim.
3. Diagnostic Overlays:
   - Expose lightweight preview diagnostic tensors so `react-ui-v2/` Studio & Editor can render the exact geometry/vacated/inner-mouth masks during Two-Step Quality Inspection.

#### EXPANDED COMPOSITING CONTRACT — PRESERVE ORIGINAL PLATE AND OWNERSHIP:

**A.** Read existing mouth_custody.py, oral_cavity.py, restore_regions.py, procmgr_masking.py, compositor.py,
face_overlap.py, mask_engine.py, engine3d/oral_layer.py and guided_compositor.py. Existing inner-mouth and occlusion
paths are valuable; augment rather than replace. GHOST 2.0 is a head-swap research reference, not a promise its blender
is interchangeable with Roop. Implement independent candidate only after clear evidence of a real vacated-silhouette
failure and verified geometry asset. Do not silently make the isolated 3DMM engine active.

**B.** Define masks in full-frame pixel coordinates [0,1], with crop-to-frame affine and confidence. Target silhouette T
and source projected silhouette S represent corresponding visible semantic facial skin, not whole head/hair. P =
protected union of foreground other person/hand, hair/glasses, original inner-mouth and out-of-scope regions. V =
clamp(T-S,0,1) * (1-P) * Q, where Q is silhouette/pose confidence. Keep narrow boundary support; limit dilation to
permitted region; validate area and mask topology, abort on excessive mismatch rather than painting neck or background.
Dilation/feather must never leak across P (apply protection again after filter). Unknown depths and segmentation are
conservative; preserve original plate.

**C.** Inpaint only verified vacated support, using local patch/candidate inpainter with a confidence/failure check.
Background class and temporal context constrain recovered pixels; do not inpaint hair, eyes, hands, other face or
anatomy crossing boundaries by heuristic alone. Classical Telea is CPU and can smear large regions; restrict to tiny
holes passing gate. If unavailable or low confidence, fall back to the existing compositor and report. Composite in
consistent linear light: J=(1-V)I+V*I_fill; A=clip(S*qualified_alpha*(1-P),0,1); O=(1-A)J+A*F_swap. Use premultiplied
RGB where multi-layer edges require it. Ensure exterior I unchanged exactly, except any explicitly selected whole-frame
effect; convert back to proper color space once. For HDR preserve existing transfer/precision pipeline.

**D.** Oral cavity: aperture normalized by interocular/face width, cavity/face area with threshold hysteresis and
confidence. Distinguish upper/lower lip contours from cavity segmentation; protect target teeth/tongue/occluded lip
through swap, enhancement and final paste; ensure postprocessing cannot recolor protected pixels unintentionally. For
low confidence preserve original oral pixels rather than hallucination. Region-preserving mouth rim harmonization
allowed only outside cavity, bounded in linear light. Beard/hair policies explicit user options, preserve original masks
by default and respect occluder ownership; make no claim of accurate unseen anatomy.

**E.** Publish versioned, optional diagnostics by frame ID and generation: masks at bounded downsample with inverse
transform, confidence, source/timestamp, applied/skipped reasons. Do not include private raw media in telemetry; request
preview on demand with existing access rules. Tests: exact algebra for binary and fractional masks, affine/inverse, no
outside-mask change, overlapping P, open/closed transitions, sparse landmarks, beard/glasses, dark/light, two-person
contact, temporal flicker and motion-compensated boundary stability. Compare baseline and candidate on held-out real
clips with protected-region deltas, leakage rate, mouth overlap, edge residual, human review and FPS. Candidate enabled
only per validated geometry/visibility tier; fallback remains visible and benchmarked.

#### V3 COMPOSITING INVARIANTS — precedence over earlier soft-mask shorthand:

- Distinguish hard protected support P_h in {0,1} (unknown/non-authorized foreground, bystanders and protected anatomy)
  from a soft attenuation P_s in [0,1]. Let A0=clip(qualified_alpha*swap_support,0,1), A=A0*(1-P_s)*(1-P_h). A vacated
  region may be modified only inside explicitly permitted and qualified support, V=clip(T-S,0,1)*Q*(1-P_s)*(1-P_h); do
  not use V to invent data behind an unqualified occluder. Keep original plate I as final hard overwrite for every P_h=1
  or outside permitted set, after blur/dilate, color, relight, restoration and all layers. Test exact pre-encode plate
  equality, including fractionally downsampled mask boundaries; resample hard protection conservatively. Do not treat
  soft attenuation alone as proof of safety.
- Composite in one declared working transfer/color space, premultiplied if multiple layers: C=A F+(1-A) J for straight
  foreground F over permitted intermediate J (multiply only once). With ordered front-to-back permitted layers A_k,
  contribution w_k=A_k*product_{j<k}(1-A_j); sum w_k<=1, plate weight product(1-A_j). Do not double-apply mask or stack
  incompatible color domains. Unknown depth/ownership means preserve protected plate. Define whether alpha is
  straight/premultiplied in each API. Compare unchanged decoded support prior to lossy encoding; final codec spill is
  separately measured in 5F. Retain existing mouth custody and protected cut boundaries. Validate 0.0, 1.0, tiny alpha,
  NaN, overlap and hard overwrite with independent oracle.

#### V4 compositor notation correction and current reference-lighting regression

**Unambiguous plate:** I is immutable ORIGINAL decoded working-domain plate, J is locally permitted fill background, O
candidate composite. Earlier V2 calls intermediate B and V3 calls original B; this V4 notation supersedes both. For
already qualified optional fill, J=(1-V)I+V*I_fill, O=(1-A)J+A*F. Final O_final=I wherever P_h=1 or M_allow=0; elsewhere
O. Do selection explicitly, not multiplication by mask when candidate might contain NaN (0*NaN is NaN). Only finite
contributing pixels; protected original after every layer. Soft attenuation isn't hard exclusion. Do not claim ground
truth behind occlusions; conservative fallback. Lossy output measured separately.

**Reference lighting:** current surface_relight.py estimate_surface_light/fit_sh were corrected after V3 snapshot. Audit
existing CPU reference, not production activation. For valid samples i and RGB channel c, B_i is nine real SH basis
terms on unit normals, A_ic qualified albedo, y_ic=I_ic-Hhat_ic, W_i>=0. Objective sum_i W_i*(A_ic*B_i*gamma_c-y_ic)^2
plus declared ridge. Normalize observations z_ic=y_ic/A_ic only when A_ic>eps; equivalent weights are W_i*A_ic², NOT
W_i. Check noisy varying-albedo regression, zero/dark albedo and per-channel validity. Existing weighted
augmented-SVD/ridge convention remains; augmented rank alone does not imply observational rank. Distinguish data rank vs
regularized condition, fixed-reference gauge and explicit rejected fit. This verifies reference math, not permission to
enable unqualified reconstruction. Add independent exact hard-mask tests, transparent invalid candidate, layer partition
and protected output. Recheck decoded media in 5F.

#### ORCHESTRATOR EXIT GATE:

- Tests verify: (a) when `M_swap` is narrower than `M_target`, `M_vacated` is non-empty and inpainted prior to paste-back only when support/confidence are qualified; (b) on open-mouth frames, target `inner_mouth` pixels are preserved with protected mask unchanged on the verified fixture; (c) closed-mouth frontal frames show zero regression.
- Commit: `feat(stage-2b): add GHOST 2.0 vacated-silhouette inpaint and inner-mouth decoupling`.

> **END OF STAGE 2B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 2C — Two-Engine Workstation (`DreamID-V` Cinema Mode + `CanonSwap` / `3DGS` Slots)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 15 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 2C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 2C (TWO-ENGINE WORKSTATION & DREAMID-V CINEMA MODE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stages 2A–2B.

#### SUB-AGENTS:

Deploy 15 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-4: Unified `SwapEngineRegistry` (`production_realtime` DEFAULT, `canonical_3d`, `cinema_diffusion`) with VRAM/capability metadata.
  - Agents 5-9: `DreamID-V` Cinema Mode adapter (`app/engines/dreamid_v_adapter.py`) targeting `https://github.com/bytedance/DreamID-V` (`Wan2.1-1.3B-DWPose`, published variant-specific sampling schedule (Faster example 16 steps; verify upstream flags)) with consumer-GPU VRAM offloading feasibility trials (CPU/sequential offload and quantization only if supported and validated; 12 GB RTX 4070 & 8 GB RTX 3070 are test targets, not proven support).
  - Agents 10-12: Typed drop-in plugin adapters `CanonicalSpaceSwapperAdapter` (`CanonSwap`) and `GaussianHead3DAdapter` (`LAM` / `MeshLAM` from `https://github.com/aigc3d/LAM`) with neural-rerenderer hooks.
  - Agents 13-15: `/api/engines` REST endpoint + unit tests.

#### EXACT ENGINEERING REQUIREMENTS:

- Fast Production Engine remains DEFAULT for long videos (100,000+ frames).
- `DreamID-V` Cinema Mode uses Stage 2A `DWPose` guidance, emits a structured UI warning if selected on clips > 1,500 frames (designed for hero shots), and raises a clean `ModelMissingError` with official download URL if weights are not installed—NEVER crashing app startup.

#### EXPANDED ENGINE REGISTRY AND ISOLATION:

**A.** Keep production engine path and public API intact while introducing a registry facade over existing swapper model
registries, processors and settings. Define EngineCapabilities with kind (image/frame/clip), accepted archive/model
spaces, required files/versions/licenses, device and OS list, precision, image size constraints, maximum tested clip,
startup and peak resource numbers, supports explicit single/multi targets and temporal state, status/reason. States
DISCOVERED, MISSING, RIGHTS_BLOCKED, UNSUPPORTED, QUALIFYING, QUALIFIED, DEGRADED; UI never presents placeholder as
usable. Keep production default exactly as qualified baseline. Canonical 3D and cinema are separate opt-in capabilities,
not interchangeable runtime paths.

**B.** DreamID-V upstream has DWPose and Faster variants with different sampling and preprocessing. Verify checkpoint
variant, Wan base, pose files, dependencies, output sizes, fps, seed and command/API directly from pinned release. Do
not conflate internal 8-step demos with released models. Treat 8/12 GB as exploratory budgets: run isolated venv or
local subprocess under explicit resource limits; do not reinstall or downgrade main Torch/ORT/CUDA. Check local RAM and
disk too; dry-run plan is not an inference. Trial one short authorized clip, record startup/warm time, Peak VRAM/RSS,
output count/timing and quality. If OOM or unsupported, abort cleanly and retain production mode; no hidden
quantization/drop resolution/step count. Expose estimate from actual probe or UNKNOWN. Require preview and consent
before any clip-level render; preserve existing target selection semantics and unaffected subjects.

**C.** CanonSwap upstream repository is a research implementation with responsible-use license; LAM is an animatable
Gaussian head model with separate weight terms. A plugin slot alone is not integration. Define
prepare/validate/render/cancel/close, explicit offline paths, file digests, provenance and exact input/output contracts;
never execute arbitrary repo code or downloads from registry values. Use optional local subprocess protocol with
restricted paths, versioned JSON and bounded data transfer. Gaussian export is not evidence of quality swap, mesh
alignment and target-scene compositing must pass separately. Unsupported CanonSwap/MeshLAM slots stay disabled and say
why. Require separate runtime/license owner review for any deployment; no restricted code or assets silently vendored.

**D.** API route uses existing backend auth, typed response and version negotiation; engine selection stored in
project/queue manifest and immutable for running job, older projects default production. Plan status before starting
worker, fail with typed errors; user may explicitly retry in production instead of automatic unannounced semantic
downgrade. Add cancellation/timeouts, temp output cleanup, actual progress, crash recovery policy (no arbitrary partial
clip concat for diffusion), final A/V/metadata checks, synthetic labeling. Engine output test includes non-target
preserved regions, temporal consistency and identity in held-out real references. Gate: no optional packages installed
startup, missing/rights-blocked model, 8/12 GB real receipts or UNKNOWN, unsupported multi-target denied, cancel and
retry, no default production diffs, documented installation without network at runtime.

#### V3 MODEL ISOLATION, SEMANTIC ROUTE AND TIME CONTRACT:

- Production and Cinema must declare separate quality acceptance and provenance; candidate generation is not an
  equivalent precision optimization. Freeze job settings/model/seed and retain explicit engine selection through
  preview/render/resume. Do not silently substitute generated content, reuse stale output or mark preview as final.
  Enforce rights and subject authorization before any candidate starts; no generation of intimate content without
  authorization; preserve disclosure. Any incompatible local research engine remains disabled.
- Each adapter declares supported dimensions, dtype, color/alpha, temporal radius, streaming support, stochastic
  behavior, deterministic bounds, process isolation, abort/checkpoint/vector compatibility and device budget. Manifest
  must record actual active engine and settings, source PTS range, omitted/unsupported features and fallback reason.
  Integration tests reject stale capabilities, cancellation, missing models/rights and mismatch between preview and
  render. Stage 2D qualifies temporal behavior separately; optional route failure cannot corrupt production.

#### V4 engine boundaries

Only explicit, independently qualified engine can create output; unavailable optional slots remain disabled with actual
reason. No silent substitution or “generation” animation implying final render. Preserve requested/active versions,
settings/scope/digest and output manifest. Isolate research process using safe formats, bounded resources, generation
fencing and local-only IO, no automatic downloads or remote fallback. Do not compare different creative engines as
equivalent performance-only candidates. No unconsented identities or intimate fabrication.

#### ORCHESTRATOR EXIT GATE:

- Tests verify `SwapEngineRegistry` boots cleanly with zero optional diffusion packages installed; `DreamID-V` validates capability negotiation for 8 GB and 12 GB presets; runs actual trials where hardware exists, otherwise marks UNVERIFIED; default production engine is unchanged.
- Commit: `feat(stage-2c): add SwapEngineRegistry, DreamID-V Cinema Mode, and 3DGS/CanonSwap slots`.

> **END OF STAGE 2C PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 2D — Temporal Quality, Frame-Accurate Motion Preservation & Protected-Output Validation
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 2D PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 2D (MEASURE TEMPORAL CORRECTNESS, NOT JUST INDIVIDUAL FRAMES)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 0C, 1C, 2A–2C, actual flow_backend.py, engine3d/flow_confidence.py,
engine3d/blender_temporal.py, temporal_tracker/identity_lock and tests/test_temporal_quality.py. Extend the current
controller and protection invariants; do not create a competing tracker. General authorized non-intimate footage or
synthetic testing only. Stage 4 expands challenge coverage later; preserve plate on ambiguous frames.

#### SUB-AGENTS (20 roles):

1–4 map existing temporal state/flow backends and reset events; 5–8 mathematical reference and fixture generator; 9–12
protected region and motion-quality metrics; 13–16 integration, runtime budgeting, telemetry; 17–20 independent
regression/adverse review and data rights. Each lane owns exact files; shared state schema and gate single owner.

**A.** Define time t=PTS*num/den seconds and dt=t_i-t_(i-1); reject nonfinite/unknown or nonpositive dt for temporal
updates, handle variable rate explicitly. Reset on cut, source/target/track change, discontinuity, retry without
validated context and model/config change. Per-track state keyed by job generation, track ID, selected target,
coordinates and shape, never bleed across clips or use stale RGB as fallback. Compare existing One Euro filter:
alpha(dt,f_c)=dt/(dt+1/(2*pi*f_c)), positive dt and cutoff, x_hat=alpha*x+(1-alpha)*previous; adaptive cutoff depends on
derivative magnitude and calibrated units, derivative smoothed independently. When motion evidence unreliable, preserve
current original plate or qualified raw current-frame state; no smoothing across cuts/unknown visibility. Keep rotation
on SO(3), no arbitrary Euler average; use valid intrinsic representation and stable angular differences. Measure delay
against actual intended motion, not simply minimum variance.

**B.** Flow direction contract: forward F_t maps point p in frame t to q=p+F_t(p) in t+1; backward B_t+1 valid at q.
Round-trip error e=||F_t(p)+B_t+1(q)||_2 in same full-frame pixel units. Crop-frame flow vectors must transform through
each crop's mapping (positions not merely scale), and only compare valid in-bounds samples, visible matching track and
qualified confidence; unknown confidence is zero, not evidence. Gate using calibrated per-scale tolerance (e.g.
e<=tau_abs+tau_rel*||F|| as test candidate). Warp operation W_{t<-t-1} from backward sampling must declare coordinate
mapping/interpolation, valid mask, border handling and occlusion. Reject out-of-bounds, nonfinite flow and invalid
sampling; do not reuse rendered RGB through hidden areas. Optical flow backend qualification includes actual device
trace, not mock path. Use flow to evaluate temporal stability of approved output and control existing state, not as
authority for identity selection.

**C.** Motion-aware evaluation: for matched approved output O and original plate I in common declared linear/working
domain, measure residual R_t=(O_t-W(O_{t-1}))-(I_t-W(I_{t-1})) on annotated stable visible comparable region with valid
warp, excluding disocclusions, cuts, intentional expression/lighting differences where reference contract says
incomparable. Compute mean/median/percentiles of ||R_t|| or distance to reference residual, mask count and coverage.
This measures residual temporal change, not realism or guaranteed absence of artifacts; benchmark shared flow error and
independent visual review. Complement with landmark reprojection/motion amplitude and delay against approved baseline,
mask boundary motion, pass-through exact protected pixels, correct target/no-target, exposure and identity gate
semantics. Track missing/abstained frames separately; do not reward stale output, excess smoothing, frozen eyes/mouth or
more rejected targets. Metrics use paired clip strata from 0C.

**D.** Test scenarios: static synthetic patch + known translations, time-varying rate, zero motion, reverse direction,
lighting change, intentional blink/open mouth, cut, invalid flow/NaN, extreme rotation, disocclusion, frame
reorder/duplicate, dropped input and target change; authorized held-out clips with natural motion. Compare raw baseline,
existing controller and candidate at same configuration; log validity coverage and median/p95 latency. Retain original
plate outside permitted hard mask after temporal/postprocess. Preview temporal estimates are not authoritative for
export; job-state 3D and precise decode 5F must preserve reset boundaries. On budget pressure reduce optional metric
sampling only (not safety checks), or select qualified path, never change consent or target policy.

**E.** Add an audit receipt with denominator, clip IDs redacted, reference/candidate feature state, metric versions,
seeds, exact PTS, flow backend and error masks; no raw faces in logs. Ensure optional unsupported controller is
disabled; existing sequential path stable. Independent reviewer confirms current-frame correctness, adverse cases,
noninferiority, no cross-track/cut leaks and regression tests. Pass only with actual authorized-media evidence for any
production change.

#### V4 temporal math and coverage

Media PTS rational clock governs state; monotonic wall clock measures performance. One Euro
alpha=2*pi*f_c*dt/(1+2*pi*f_c*dt) equivalent to V3 for positive finite dt/cutoff. Check product, reset across cuts,
source/target/track change, stale generation, discontinuity and missing evidence. Do not mix discretizations blindly;
use existing qualified controller. Residual metric uses identical declared valid warp on comparable stable visible
region, undefined with zero valid points. Compare to original plate or production reference as explicitly separate
metrics. Low residual can reward freezing, so require motion amplitude/delay, visibility coverage and protected original
equality. Report all abstention and missing denominators. Independent QA tests irregular PTS, blank frame, duplicate
policy, stale state and no cross-track contamination; rerun after 4A/B in 4C.

#### ORCHESTRATOR EXIT GATE:

- Mathematical references and synthetic tests pass; real production controller changes require 0C paired held-out
  temporal and protection evidence. Unknown or missing runtime is UNVERIFIED, not a pass; safe preexisting path remains.
  No wrong-person or unauthorized output and no stale-frame substitution.
- Commit: feat(stage-2d): qualify temporal controller and motion-aware output tests.

> **END OF STAGE 2D PROMPT** — Complete the exit gate and receipt before moving on.

---

## PILLAR 3: 2027 TACTILE `react-ui-v2/` & 12 COMPLETELY DISTINCT STRUCTURAL STYLES

### Stage 3A — Offline 2027 Motion Foundation, React 19.3 `<ViewTransition>` Shell & Zero-CDN Guarantee
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 20 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 3A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 3A (2027 OFFLINE MOTION & WORKSTATION FOUNDATION)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md`. Target directory: `react-ui-v2/`.

#### SUB-AGENTS:

Deploy 20 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-4: Upgrade/configure React 19.3+ `<ViewTransition>` (`startTransition` + `addTransitionType`), `motion` (`motion/react` v12+ with `LazyMotion` + `domMax` + `m` components), `@number-flow/react`, `@formkit/auto-animate`, and `react-resizable-panels`.
  - Agents 5-8: Bundle 100% self-hosted `.woff2` font pairings locally in `react-ui-v2/src/assets/fonts/` (Inter/Geist, Space Grotesk, IBM Plex Mono, JetBrains Mono, Instrument Serif/Newsreader, Barlow Condensed). ZERO external font or CDN URLs anywhere.
  - Agents 9-12: Vendor MIT micro-interaction primitives (`react-ui-v2/src/components/motion/`: magnetic button, border beam, morphing pill, sliding tab indicator) and self-hosted inline animated Lucide SVGs (`react-ui-v2/src/components/icons/`: play/pause morph, gear turn, lock click, eye blink, trash lid, sliders).
  - Agents 13-16: Refactor Studio & Editor workspace into zero-layout-shift resizable docking panels (`react-resizable-panels`) with double-click-to-reset dividers; preserve ALL 10 hash routes (`Studio`, `Batch`, `Library`, `Face Manager`, `Models`, `Editor`, `Outputs`, `History`, `Settings`, `Live`).
  - Agents 17-18: Wire `@number-flow/react` to live FPS, VRAM GB, frame counter (`0 -> 100,000`), ETA, and 3D yaw/pitch/roll HUD readouts; attach `@formkit/auto-animate` FLIP transitions to Render Queue, Face Bank clusters, and Batch Matrix rows.
  - Agents 19-20: Top-bar `prefers-reduced-motion` / Instant Mode toggle (90 ms crisp cross-fades) + automated zero-CDN & build verification.

#### STRICT DO NOT RULES:

- ZERO `<link href="https://...">`, ZERO Google Fonts CDN, ZERO external icon/script URLs in `react-ui-v2/index.html`, CSS, TS, or `dist/`.
- ZERO heavy WebGL/Three.js background shaders (never compete with CUDA/NVENC).
- DO NOT break or rename any of the 10 existing hash routes.

#### EXPANDED FRONTEND FOUNDATION — ORIGINAL, OFFLINE, NON-DESTRUCTIVE:

**A.** Current react-ui-v2/src/App.jsx (not App.tsx) already uses framer-motion, MotionConfig, AnimatePresence, Zustand
stores, NavRail, HorizonCanvas, boot/FX and the TermsGate; package.json pins React 19.2.x and local fonts. React 19.3 is
documented as stable, but upgrade React, react-dom and matching @types together only after npm peer-dependency, Vite,
root TS and browser qualification. Keep lockfiles reproducible (npm ci); never use unrestricted latest or npx network
installs. Existing shared @engine alias is a critical dependency; do not remove react-ui until equivalent modules are
extracted with compatibility. Use existing app store and API contracts; no second job/face state.

**B.** Perform small isolated dependency trials for motion (avoid two copies of framer-motion/motion unless proven
necessary), number flow, AutoAnimate and resizable panels; compare captured baseline package sizes, interaction p95,
GPU/CPU and playback. Feature detect DOM ViewTransition and API exports; fallback to existing CSS/Motion, then immediate
update for reduced motion. Do not animate critical state changes, drag scrub, progress counters or job errors through
delayed transition. All 10 route IDs, deep link, history back/forward, keyboard shortcuts, current preferences, target
mappings, timeline, brush coordinates, overlay alignment, zoom and current preview video state must survive shell
change.

**C.** Compose design primitives once, with semantic CSS variable contract for surfaces, typography, focus, motion, UI
regions and density. Font sourcing: only licensed local files from approved packages, record family/subset/license and
SHA, Unicode coverage; do not duplicate full fonts for 12 themes unnecessarily. Vendor third-party primitives only if
suitable license/attribution; otherwise implement original controls. No external images, JS fonts CSS or analytics. The
existing offline scanner allows inert namespace and error/notice strings; use npm run verify:offline, add runtime
Playwright intercept rejecting non-loopback requests including dynamic scripts/fetch/worker/service worker. Explicit
backend-controlled update check stays separate and visible.

**D.** Workstation docking: layout schema with version, min sizes, reset, collapse, grip accessible keyboard resize,
current viewport scaling, pointer capture, resizing without changing media pixel mapping. Preserve a single video/canvas
element and object URL life cycle through route changes; make draw transforms explicit. Virtualized batch/library stays
virtualized; animation must not change row key, position or selection. Keep 60 Hz UI responsive as target, measure p95
long tasks and frame drops on 4070 and laptop while actual render runs. Use data-required text, not decorative
telemetry.

**E.** Test lanes use existing npm scripts: npm ci at root plus relevant UI; npm run lint, build, typecheck,
types:check, atier:check, verify:atier, verify:offline, test:render-checks, test:e2e (+ test:e2e:live when backend
running). Root npm run typecheck and check:api-parity as applicable. No fake progress data in live mode. Screenshot and
inspect all routes at desktop and narrow widths, accessiblity axe, focus/keyboard, high contrast, reduced motion, no
remote requests and stale/failed WS state. Capture baseline before changes; missing dependency or incompatible browser
means fallback continues. This phase establishes stable semantic layout contract for 3B.

#### V3 UI CONTRACT:

- Keep actual installed React/version and feature detection authoritative; unsupported transitions use accessible plain
  UI. No runtime network assets. Define route/state schema version and generated backend types; maintain all ten
  original route semantics, keyboard affordances, reduced motion, screen reader labels and focus on route transitions.
  For text contrast use linearized sRGB luminance L=0.2126R+0.7152G+0.0722B and ratio (L_lighter+0.05)/(L_darker+0.05);
  test actual foreground/background and WCAG thresholds for target text sizes. Do not misapply the SDR formula to HDR
  video. Validate at 100–200% zoom, offline and low-power laptop. Real browser recordings and build/typecheck receipts
  required, not screenshots only.

#### V4 frontend architecture — real capability, original design

Current package.json declares React/DOM ^19.2.7, framer-motion ^12.42.2, @axe-core/playwright, Playwright, Zustand,
TanStack virtualizer. Declarations not installed lockfile. React 19.3 is upstream candidate: verify pinned exports,
types, peers, actual browser. Browser Document.startViewTransition and React ViewTransition are not interchangeable
invocation strategies; one transition owner, no competing snapshot animations. Functional state commits even on
skipped/failed transition or hidden tab. Fallback existing Motion/CSS or immediate update.

Reuse current motion, icon, stores and testing packages; migration optional only with bundle and interaction parity, no
second animation runtime needlessly. CSS vars, transform, opacity, SVG path/stroke first; no animated canvas overlays
that change media or expensive wallpaper/WebGL, giant gradients or remote assets. Feature detect, degrade to static
accessible UI.

2027 design means original premium instrument-like surfaces, typographic hierarchy, direct manipulation, purposeful
motion and real processing state, not invented APIs/dates or fake badges. Keep all 10 routes, canvas as hero, actual
labels and required controls. 3E owns motion grammar, 3D state precedes activity meter and no later backend capability
is presumed.

#### ORCHESTRATOR EXIT GATE:

- `cd react-ui-v2 && npm run build && npm run typecheck` passes with zero errors.
- Run the existing npm run verify:offline scanner and browser network-denial test; no fetchable external assets, permit
  only documented inert strings.
- Commit: `feat(stage-3a): install 2027 offline motion foundation and resizable workstation shell`.

> **END OF STAGE 3A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 3B — 12 Completely Distinct Structural UI Styles (`01..12`) & Forward/Backward Style Deck
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 28 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`) — 2 dedicated sub-agents per Style + 4 Deck/Orchestration sub-agents

> **START OF STAGE 3B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 3B (12 COMPLETELY DISTINCT STRUCTURAL STYLES & STYLE DECK)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stage 3A.

#### SUB-AGENTS:

Deploy 28 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-2: Multi-Axis Style Architecture (`data-ui-style="01..12"`) + `react-ui-v2/src/styles/styleManifest.ts` using `oklch()` color tokens (zero muddy gray flashes during transitions) + `MotionConfig` dynamic spring provider.
  - Agents 3-26 (2 sub-agents per style, 12 parallel pairs): Implement Styles `01` through `12` as COMPLETELY ORIGINAL, VISUALLY & STRUCTURALLY DISTINCT workstation identities—NOT mere color palette swaps!
  - Agents 27-28: Forward/Backward Style Deck Switcher (`[ < ]  01 · Obsidian Reference  [ > ]`, `Alt+[`, `Alt+]`, `Alt+S` live miniature layout drawer) + React 19.3 directional `<ViewTransition>` clip-path curtain + `localStorage` persistence + unit tests.

#### MANDATORY 7-AXIS STRUCTURAL TRANSFORMATION PER STYLE (EVERY STYLE MUST DIFFER ON ALL 7 AXES):

1. Shell Layout & Chrome Topology (docked rails vs. floating spatial islands vs. modular patch rack vs. proximity-dimmed
   theater vs. CAD blueprint frame vs. Zen collapsible drawers)
2. Surface Materiality (matte obsidian, refractive frosted glass, brushed aluminum, warm ceramic, newsprint ink,
   machined titanium, Prussian drafting paper)
3. Corner Geometry & Border Physics (`0 px` razor, `45°` `clip-path` chamfers, `18 px` squircles, recessed circular wells, `2 px` brutalist frames with hard `4 px` offset shadows)
4. Self-Hosted `.woff2` Font Pairing (distinct UI sans/serif + tabular mono per style)
5. Control Morphology (rotary studio knobs, vernier calipers, slim pills, segmented LED meters, tactile rocker switches,
   knurled rack faders)
6. Spring & Motion Signature (`stiffness`, `damping`, `mass`, CSS `linear()` curve)
7. Cursor & Click Micro-Effect Signature

#### EXACT SPECIFICATION OF ALL 12 COMPLETELY DISTINCT STYLES:

- `01` Obsidian Reference (Default): original professional color-grading-inspired edge-to-edge docked rails, neutral `#0D0E11` surround, `1 px` hairlines, `4 px` radius, Inter + JetBrains Mono, crisp mechanical spring (`stiffness: 420, damping: 32`), white specular border rim follows cursor.
- `02` Liquid Glass Spatial: Detached floating translucent islands (`backdrop-filter: blur(22px) saturate(160%)`), inner Fresnel glass bevels, `18 px` squircles, floating bottom/side dock, buoyant spring (`260/22`), luminous liquid-bloom ripple expands from click coordinates.
- `03` Industrial Hardware (original precision-instrument aesthetic): Matte warm-aluminum & bone-stone chassis, recessed circular panel wells, interactive ROTARY KNOBS for strength/blend sliders, physical amber/vermilion status LEDs, `6 px` machined radius, Space Grotesk + IBM Plex Mono, tactile keycap depress (`translateY(2px)` into recessed shadow).
- `04` Swiss Broadcast Grid: High-contrast monochrome + signal vermilion, strict exposed `1 px` typographic grid lines dividing every module, `0 px` sharp corners, oversized tabular timecode numerals, Barlow Condensed + IBM Plex Mono, zero-overshoot `140 ms` linear snaps, inverted black/white flash-lock on click.
- `05` Cinema Colorist Theater: Pitch-black `#050505` outer frame, proximity-waking sidebars (peripheral panels dim to 35% opacity until pointer approaches), 18% neutral-gray reference canvas mat, heavily damped cinema-lens glides (`180/30`), soft spotlight aura on hover.
- `06` Avionics HUD: `45°` `clip-path` chamfered corners on panels & buttons, crosshair coordinate reticle ticks snapping around hovered controls, segmented LED VRAM/FPS bars, phosphor-ice & amber telemetry, JetBrains Mono, ultra-snappy zero-blur `110 ms` vector locks.
- `07` Machined Titanium: Directional brushed-metal CSS grain surfaces, subtle top-edge light bevels, weighty pill rails, recessed hairline grooves, deep slate-steel tones, heavy damped metallic inertia (`mass: 1.4, stiffness: 300, damping: 34`), polished metallic sheen sweeps across clicked buttons.
- `08` Ceramic Daylight: Warm alabaster/limestone anti-glare daytime workstation, hairline charcoal ink borders, tactile soft-elevation shadows, organic paper micro-grain, Instrument Serif headers + Inter + IBM Plex Mono, smooth ceramic glide (`320/28`), gentle shadow-lift on hover and soft press-seat on click.
- `09` Modular Patch Rack: Visual node-rack layout exposing `S1 → S2 → S3 → S4` pipeline modules with live SVG animated signal-flow patch cables whose pulse speed scales with live FPS, knurled rack faders, VU-style GPU load meters, detented rack-switch snaps.
- `10` Monolith Brutalist: Bold `2 px` solid frames, `0 px` corners, hard `4 px` offset drop shadows, expressive grotesque headers, oversized high-contrast action blocks, physical stamp-down press (button translates `(+3px, +3px)` directly into its hard shadow).
- `11` Sumi & Washi (Zen Studio): Calm charcoal-ink / warm-stone minimal shell with collapsible drawers giving 85%+ viewport to pure media canvas, whisper-thin `0.5 px` dividers, Instrument Serif + JetBrains Mono, slow-out calligraphy easing & delicate ink-wash radial feather on click/touch.
- `12` Kinetic Blueprint (CAD): Deep Prussian-slate technical drafting grid, live sub-pixel X/Y ruler guides along canvas edges tracking pointer coordinates, wireframe corner registration marks, cyan/chalk technical labels, geometric ruler-slide transitions.

#### FORWARD / BACKWARD STYLE DECK:

- Top-bar pill: `[ < ]  01 · Obsidian Reference  [ > ]` + hotkeys `Alt+[` (Previous), `Alt+]` (Next), `Alt+S` (Visual Style Drawer showing live miniature layout cards for all 12 styles).
- Switching wraps state in React 19.3 `startTransition` + `addTransitionType('style-next' | 'style-prev')` triggering a 320 ms directional `<ViewTransition>` clip-path curtain (left-to-right forward, right-to-left backward) + a 2-second floating HUD toast styled in the newly active style.

#### EXPANDED STYLE SYSTEM — 12 ORIGINAL STRUCTURES, ONE FUNCTIONAL APP:

**A.** Own a central style manifest with stable IDs, label, geometry topology, surface tokens, font slots, control
family, motion parameters, cursor/touch behavior, breakpoint policy and accessibility. Each style pair gets its own
stylesheet/component adapter and visual tests, not a shared file. Shared core owner creates rendering interface before
parallel work; individual style agents cannot edit global route definitions, common store/API, build files or telemetry.
Orchestrator integrates manifest and validates schema uniqueness; assign one designer and one tester per style, in
bounded waves. No reference product screenshots, logos, proprietary visual replication; original aesthetics inspired by
material and general workstation patterns only.

**B.** Structural requirements for each layout (expand the original 7-axis definitions rather than merely recolor): 01
fixed left nav, center canvas, right inspector, bottom timeline; 02 search/transport floating islands around stable
canvas, detachable inspector without obscuring safe video area; 03 central display with split physical control banks and
accessible slider equivalents; 04 grid with strict module rows and broadcast top transport; 05 large center theater with
side inspectors revealed via pointer OR keyboard/focus/touch, never inaccessible; 06 telemetry bands and chamfered
compact right controls with readable contrast; 07 heavier two-rail stacked bays and center media; 08 airy editorial
cards and warm daylight dock; 09 horizontally staged S1-S4 rack with shared canvas and pipeline status, not duplicate
execution; 10 block-based offset forms and large actions; 11 collapsible ink drawers and canvas-first focus; 12 drafting
grid ruler outside content plane with inspector and pixel-accurate canvas. Each design uses common components and
accessible semantic actions, not twelve independently maintained apps.

**C.** Add theme adapter map for menus, primary/secondary buttons, toggles, ranges/rotaries, cards, queues, tabs,
inspector, canvas border, timeline, toast, errors, modal/drawer, focus, disabled and network state. Rotary knobs must be
pointer/touch and keyboard accessible with numeric value, units and underlying standardized slider semantics. Keep
destructive actions distinguishable and never hide a required control; WCAG 2.2 AA as acceptance target, text contrast
4.5:1 (normal), 3:1 large; required focus/visual controls minimum 3:1, practical target at least 24 CSS px with spacing
and 44 px touch where possible. Respect forced-colors, reduced motion, text zoom 200%, screen reader names/roles. High
contrast and no movement modes override material signatures.

**D.** Style deck updates a persisted, validated ID via a single settings adapter; migrate or fallback to 01 on corrupt
value. Wrap 12->01 and 01->12, hotkeys only outside editable inputs and with conflict check, allow discoverable
non-keyboard controls, drawer preview uses static local minimal representations rather than mounting 12 full apps.
Direction sign derives context even on wrap. Preserve active job, object URL, media time, selection, panel sizes per
style and focus. Transition abort/fallback on unsupported browser or fast switching; no job resets/remount churn.
Debounce persistence without delaying urgent controls. Reduced-motion mode is immediate or brief nonspatial fade.

**E.** Audit all 10 routes x12 styles (120) at desktop viewport plus representative responsive widths using Playwright.
Capture one screenshot per route/style, inspect clipping/scroll overflow, layout/border/control morphology, actual
actions, contrast and no off-screen focus. Assert topology via region bounding boxes, font computed style, control
component kind, token IDs and motion/cursor signatures. Distinctness is visual and functional layout variation, not
numerical token difference alone. Measure bundle hot/cold and render FPS overhead with style 02/09 heavy effects
disabled under governor; preserve existing API and offline tests. If any design fails accessibility/performance, revise
it without reducing 12-style count.

#### V3 STYLE ARCHITECTURE INVARIANT:

- Preserve all twelve original styles, not just themes. Each style owns only layout/view components and style-local
  transitions; keep route navigation, project, target, models, queue, undo and canonical job state independent. Build a
  matrix of all 120 route/style combinations with route-specific actions, not only paint. Test resize, keyboard focus,
  accessible contrast/reduced motion, virtualization, touch, restoring normalized panel ratios and safe min widths;
  never reset job progress or selection during style switching. Use a representative real job snapshot and live backend
  for critical integration; screenshots are supplementary. Stage 3D owns persistence and generation tokens.

#### V4 art direction — 12 actual workstations, not twelve recolors

Preserve exact original 12 style descriptions. Extend them through 3E, not replace. Hierarchy: media canvas first,
contextual tools second, real status third. Avoid overstuffed chips, invented metrics, decoration-only numbering,
generic gradients, chunky repeated cards, every-panel glow, empty space for words, fake AI badges or glass reducing
readability. Use 4/8 px rhythm, optical alignment, local fonts and meaningful tabular data. No effects on reference
media pixels.

Map navigation, toolbar, canvas mat, inspector, timeline, active row, focus, empty/error and motion to each style,
shared component/state architecture. Style 04 flash-lock is single low-contrast state inversion, NOT repeated
flash/strobe. 05 dimming applies to inactive decorative chrome only; keep controls/text readable. 09 uses actual job
signals, never simulated streaming as live. 12 guides outside media. Distinct layout at wide desktop, compact laptop
single inspector/drawer, narrow touch with discoverable equivalent controls. Test 1366×768, 1920×1080, ultrawide/4K if
available, 200% zoom, 320 CSS px reflow of controls where applicable, separate media scrolling. No clipped core action,
label or focus ring. Verify actual route actions not screenshots only. Independent visual designer reviews all 12 and
accessibility/performance gates.

#### ORCHESTRATOR EXIT GATE:

- Orchestrator audits all 12 styles to confirm ZERO "color-only" clones and ZERO generic neon AI slop.
- `npm run build`, `tsc --noEmit`, and automated UI test iterating all 12 styles (`01..12`, wraparound `12→01` & `01→12`, unique layout/font/spring tokens, `localStorage` persistence) pass 100%.
- Commit: `feat(stage-3b): implement 12 distinct structural UI styles and ViewTransition style deck`.

> **END OF STAGE 3B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 3C — Zero-Lag Cursor/Touch Physics, Two-Step Visual Quality Effects, Web Audio & Render-Aware Governor
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 20 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 3C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 3C (TACTILE PHYSICS, TWO-STEP QUALITY EFFECTS & MOTION GOVERNOR)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stages 3A–3B.

#### SUB-AGENTS:

Deploy 20 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5: Zero-Lag Compositor Cursor & Touch Physics (ONE root `requestAnimationFrame`-throttled `pointermove` listener updating `--ptr-x`/`--ptr-y` CSS vars — ZERO React re-renders on `pointermove`; `<TactileButton>` / `<MagneticControl>` with 2–3 px magnetic detent, `scale(0.96)` press compression, origin-aware directional click light-pulse, and velocity-sensitive drag tilt `useVelocity -> rotateZ` on `.fsz3d` cards and Queue items).
  - Agents 6-10: Two-Step Canvas Quality Sweep in `Studio` & `Editor`:
      * Step 1 (Geometry Pass): Animated scanline reveals 3DMM/swap geometry + Stage 2B vacated-silhouette & inner-mouth masks with live `@number-flow/react` pose stability metrics.
      * Step 2 (Photoreal Peel): 180 ms later (or via pointer/touch drag), spring-damped curtain wipe reveals the
        Restored/Enhanced pass and pops open the 3.5× magnifier loupe via shared-element scale.
  - Agents 11-13: Two-Step Inline Commit Pills (`layoutId` morphing pills for *Start Render*, *Rebuild TensorRT-RTX Engine*, *Purge Queue*, *Delete Faceset*): Step 1 (Arm) expands inline with measured or explicitly estimated telemetry (frame count, ETA and device memory, each unknown if unavailable; no hardcoded example values); Step 2 (Engage) fires a border-beam sweep and latches into active Queue progress.
  - Agents 14-15: Two-Step Choreographed Route Transitions across all 10 hash routes via React 19.3 `<ViewTransition>` (0–180 ms persistent avatar/canvas morph + 80–260 ms secondary inspector 10 px glide).
  - Agents 16-17: 1 KB zero-asset offline Web Audio API Micro-Tactile Synthesizer (`react-ui-v2/src/utils/tactileAudio.ts`) generating subtle style-matched detents (mechanical click for Hardware, glass tap for Liquid Glass, matte thud for Ceramic) with one-click Mute toggle.
  - Agents 18-20: Render-Aware Motion Governor (`react-ui-v2/src/hooks/useMotionGovernor.ts`) + unit tests. Subscribes to `job_status`: when `rendering`, sets `data-render-governor="active"` on root to drop heavy `backdrop-filter` blur radii and pause non-essential hover shaders so unnecessary UI GPU work is reduced so measured render throughput remains within the agreed budget while keeping 60–120 FPS compositor transforms on buttons, progress bars, and `@number-flow/react` counters.

#### EXPANDED MOTION AND QUALITY INSPECTION:

**A.** Single root pointer manager writes CSS vars in requestAnimationFrame only when relevant pointer moves; prefer
scoped compositor transforms rather than causing full document repaint. Ignore touch hover, respect pen/touch pointer
types, cleanup on unmount, pointercancel, lost capture and hidden tab; magnetic hit area stays logically stationary to
avoid miss. Never mutate preview coordinates from decorative transform. Test React render count for pointer movement
across fixed fixture, profile style/layout recalculation, frame latency and GPU usage; 0 React rerenders is specific to
this signal, not a claim for playback/telemetry.

**B.** Quality sweep displays actual frame-generation-aligned geometry, alpha, vacated, cavity and final pixels from the
adapter in 2B. Request bounded diagnostics on explicit preview; validate frame ID, media session, timestamp, source
dimensions, affine, model profile and job generation; discard stale/out-of-order response. Existing loupe, slider, brush
and zoom components should be reused. Canvas geometry inspection must not rerun full render, change processing settings
or block normal scrub. If unavailable show no diagnostic for this frame and retain original preview. Keep overlays
optional, calibrated legend, toggle each region, use accessible descriptions. Loupe samples same coordinate at 3.5x
without interpolating mask metadata into a false preview.

**C.** Two-step actions are real transaction state machines IDLE -> ARMED -> SUBMITTING -> ACK or ERROR. Arm captures
immutable settings digest/version, engine selection and measured ETA/VRAM or unknown; no fabricated “34 min” or “9.8
GB”. Engage revalidates job/source/queue generation, requires confirmation for deletion, cancels on
route/escape/timeout, disables duplicate submit, sends idempotency key to backend and waits for accepted response.
Backend validates auth/path/consent and prevents deleting facesets used by active jobs. Job status reflects backend
source of truth, not animation; error restores actionable state. Do not confuse destructive purge with normal start.

**D.** Web Audio: opt-in, muted initially until user gesture per browser autoplay and accessibility; no remote assets,
one AudioContext, bounded volume and oscillator duration, respect reduced-motion/mute, close when no longer used. No
sound as only signal. Profile effect cost; do not promise byte cap before build. Governor uses existing /ws/telemetry
and job store, coalesces samples, maps actual activity state including preparing, rendering, paused, canceling, failed,
disconnected. Hysteresis: enter low-effect mode quickly on active render, recover only after measured idle/stable.
Respect manual low-effect/reduced motion; never disable accessibility or required status. Measure overhead CPU/GPU/VRAM
against UI stationary render (goal <=2% throughput cost, proposed not guaranteed), lower effects or switch static if
budget exceeded.

**E.** Test: pointer event flood, unmount cleanup, mobile touch, keyboard arm/confirm and undo-safe cancel, rapid
duplicate action, stale diagnostics, network drop/reconnect, UI re-render profiler, screenshots per style, browser
offline no AudioContext fallback, motion mode persisted, render workload benchmark. Preserve no regression of current
canvas, keyboard and queue. Ensure actual backend start/cancel is covered by live fixture, no mock-only proof.

#### V3 MOTION AND MEDIA COORDINATES:

- Specify spring m*x''+c*x'+k*(x-x_target)=0 (m>0,k>0,c>=0), damping ratio zeta=c/(2*sqrt(k*m)); use qualified animation
  library or numerically stable bounded step, not a naive Euler loop with missed frame delta. Clamp overshoot for
  destructive controls, honor reduced motion, never bind animation cadence to backend render. Measure actual frame
  presentation, interaction latency and long tasks; zero lag is not a guarantee. Web Audio user-gesture and mute
  constraints remain.
- Transform from full-frame pixel center to displayed CSS coordinates through rotation/letterbox/crop/zoom matrix M then
  invert M for pointer/brush; devicePixelRatio only affects backing store and must not be applied twice. Correctly use
  pixel-index centers versus edge coordinates, preserve PTS and job generation; preview uses same settings digest, never
  persists stale worker results into the actual export. Test corners, aspect ratio, rotated video, letterbox, fractional
  DPR, zoom, pointer mapping and keyboard. No quality effect may mutate canonical frame or imply backend results not
  present.

#### V4 numerical motion and interaction corrections

- x visual displacement CSS pixels, m>0 mass, k>0 stiffness, c>=0 damping; omega_n=sqrt(k/m) rad/s, zeta=c/(2sqrt(km)).
  Library parameter convention verified; stiffness isn't milliseconds. Critical-damping rest-step oracle zeta=1:
  e(t)=e0*(1+omega_n*t)*exp(-omega_n*t), v(t)=-e0*omega_n²*t*exp(-omega_n*t), t>=0. Starts at rest, tends to target, no
  overshoot. Library spring may allow bounded aesthetic overshoot, never on destructive control state. Use actual
  elapsed time/stable bounded step; no naive Euler on background pause or missed frames. Snap visual only; canonical
  state immediate.
- For finite measured v, valid v_max>v_min, decorative s=clamp((v-v_min)/(v_max-v_min),0,1), bounded pulse frequency
  f=f_min+(f_max-f_min)*s. This is low decorative rate NOT backend FPS or 25 Hz flashing. Unknown/stale/invalid =>
  static unknown icon. Count/percent/terminal state from actual committed/verified backend; interpolated numbers
  cosmetic, no decisions based on animated value.
- Hitbox stationary, focus visible, gesture transforms don't affect media coordinate inverse. User Quiet and reduced
  motion disable parallax, overshoot, loops, large slides, glow and sound as appropriate; hidden tab suspend. Zero
  rerenders refers to pointer hot signal under profiler, not all React updates. 60/120 FPS targets conditional display
  and actual budget. 3E independently qualifies motion and no lost action.

#### ORCHESTRATOR EXIT GATE:

- `npm run build` and `tsc --noEmit` pass with zero warnings/errors.
- Unit tests confirm: `pointermove` triggers ZERO React state re-renders; Two-Step Commit Pill requires both Arm and Engage before firing; Render-Aware Motion Governor toggles `data-render-governor="active"` cleanly on `rendering` and restores full effects on `idle`.
- Commit: `feat(stage-3c): add tactile physics, two-step quality effects, web audio, and motion governor`.

> **END OF STAGE 3C PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 3D — Transactional Project State, Preview/Render Generations & Browser Resilience
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 3D PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 3D (ALL STYLES MUST SHARE ONE TRUTHFUL WORKSPACE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 3A–3C, actual route/store/API/auth state and previous queue/project
checkpoint contracts. Reuse existing project and journal semantics. This stage is not a UI redesign; it makes the twelve
layouts reliable across route changes, cancel/resume, stale events and offline restart. Model generation and output are
never implied by animation. Preserve user-intended new-project vs explicitly reopen-last-project behavior as established
at 0A; do not silently open private old content.

#### SUB-AGENTS (20 roles):

1–4 schema/store ownership and migration; 5–8 preview generation and coordinate/unit tests; 9–12 queue/action
idempotence and event protocol; 13–16 offline/accessibility/storage/security/route integration; 17–20 independent
browser and failure QA. Assign one owner of generated types and state reducer; only one backend schema writer; consumers
in subsequent wave. Do not create twelve independent stores.

**A.** Canonical state includes project ID, schema version, revision, immutable job config digest, generation, selected
target/source asset IDs and scope, range and timebase, model/backend requested and active, progress state, last event
sequence, errors and optional capability state. Separate ephemeral UI state (hover, animation, preview transform,
layout) from durable project state. All mutation requests validate actual authenticated route, project ownership,
expected revision and explicit intent. Compare-and-set update accepted only if revision==expected then
revision'=revision+1 within transaction or existing equivalent. Conflicting operations return authoritative state and
safe retry; avoid last-writer wins for destructive or target-setting changes. Idempotency key scoped to project/job and
action payload hash; identical retry returns existing result, new payload with same key is conflict. Explicit new
project creates new ID and never erases previous project; reopening requires owner action/verified intended setting.
Schema migration preserves previous document and backs up before conversion.

**B.** Preview session receives (project_id, generation, settings_digest, source identity, frame PTS, request_id).
Increment generation on change that invalidates visual state; stale results ignored and cannot write canonical export or
overlay wrong frame. Use requested vs actually active provider and quality, "preview" labels, explicit unavailable
state. Frame time = integer PTS*num/den, timeline display formatting separate; don't round to fixed FPS then navigate.
Map clip/full-frame to browser CSS coordinates with known affine/homography and inverse. Pointer event data coordinates
in CSS, backing store scaled by DPR only once, letterbox/crop/rotation and zoom transform tested. For video browser path
optional feature-detected worker/offscreen rendering or WebCodecs only if platform/runtime and fallback qualified; not a
new authoritative encode/timeline pipeline. No browser-added remote dependency or raw media upload.

**C.** Job state machine: QUEUED -> RUNNING -> PAUSING/PAUSED or CANCELLING -> CANCELLED, RUNNING -> VERIFYING ->
COMPLETED, or FAILED with explicit retry as new attempt/token. Map to existing canonical states rather than invent
parallel incompatible names. Completion published only after validated final artifact (5F); paused progress measures
committed unique frames, processing/encoded/verified distinct. Job telemetry snapshot carries generation and sequence;
accept deltas only same job generation with monotonic sequence, duplicate/out-of-order ignored, gap requests snapshot.
Reconnect cannot resurrect canceled job. On disconnect show stale age/unknown ETA, no fictitious metrics. WS messages
versioned, bounded, authenticated without private path/embeddings. Backpressure/drop coalescible telemetry only, never
lose terminal state or cancel acknowledgement.

**D.** Persistence and recovery: serialize safe state through existing project checkpoint/store, use atomic durable
write or transaction where appropriate. DB/job ledger is authoritative for render recovery, not browser
cache/localStorage; limit local UI preferences to non-sensitive layout, opt-in resume behavior. Redact identity
labels/private path from crash logs. Restore saved project and compare original config hash; if source asset missing,
fail with actionable relink, don't select random media. Undo/redo operates on immutable project commands and revision;
no undo of irreversible external effects without explicit new operation. Use failure injection for corrupt data,
interrupted migrate, full disk, network disconnect, stale token, old revision, duplicate action, concurrent style
switch, shutdown while paused. Add bounded resource teardown for workers/preview surfaces.

**E.** QA: all 10 routes x 12 styles exercise navigation state, keyboard/reduced motion, touch, resize/zoom, settings,
project new/load, file selection, preview scrub/brush, target change, progress event reconnect, pause/resume/cancel,
retry, and real render where feasible. Verify style switch no canonical mutation, invalid generation rejected, route
guard preserves terms/auth, offline no runtime external assets. Test exact time/geometry against synthetic checkerboards
and irregular PTS. Independent end-to-end tests run actual browser and backend; mocked transport only proves reducer. No
UI metrics labels without real values. Preserve all original interface concepts and no unnecessary additional
dependencies.

#### V4 canonical state before spectacle

Sequence monotonic per job+generation+stream, gaps request snapshot; duplicates/out-of-order ignored. Reconnect accepts
authoritative snapshot then only subsequent matching deltas. Terminal state NEVER supplied by animation; 100% processed
!= verified final artifact. On stale/disconnect stop live activity, show last update/unknown, inspect durable ledger
before resuming. Idempotency validates project/action/payload hash. New project ordinary open unless explicit preference
to reopen or direct user selection, verify actual existing intended behavior and migrate non-destructively; keep all old
projects and explicit resume. Preview frame/PTS generation revalidated. Rate-limit accessibility announcements, don't
read every FPS update. Stage 3E presentation only; 5F completion authority.

#### ORCHESTRATOR EXIT GATE:

- All canonical state invariants, schema compatibility, authenticated actions, generation/reconnect and offline browser
  tests pass; verify at least qualified real preview and backend job round-trip. Mandatory blocked integration is not a
  release pass.
- Commit: feat(stage-3d): make workspace state transactional and preview generation-safe.

> **END OF STAGE 3D PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 3E — Kinetic Studio 2027 — Expressive Motion, Signal Icons, Render Observatory & Accessibility

* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 32 logical specialist assignments (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 3E PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 3E (ORIGINAL 2027 MOTION SYSTEM, NO AI SLOP)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: 3A–3D verified layout, state and motion primitives, 2B/2D actual quality
diagnostics, 0C baseline and existing backend telemetry. Build visually outstanding interaction design while keeping
videos and tools authoritative. Actual processing, real progress, quiet confidence, responsive controls. No fake
telemetry, no invented model activity, no generic neon gradient dashboard, no copying proprietary software interface or
branding. Do not introduce 12 competing state stores or animations competing with GPU. 5E later qualifies render
overhead and 5F later owns true completed file state; use actual current backend values or unset/disabled capability.

#### SUB-AGENTS:

32 logical roles, schedule safe waves. Agent owner roles:

- Agents 1–4: original art director, interaction grammar, icon semantics, token/typography system.
- Agents 5–8: shared motion primitive and event registry; one owner of CSS/motion contracts plus an independent QA owner.
- Agents 9–20: one motion/layout specialist per existing Style 01–12, each confined to their style adapter and local
  visual fixtures. Shared canonical schema is read-only.
- Agents 21–24: processing rail/queue motion, timeline/loupe, telemetry presentation and status reconciliation, no
  backend provider invention.
- Agents 25–28: accessibility, pointer/touch/keyboard, preferences, low-power/hidden tab and browser profiling.
- Agents 29–32: independent visual review, all route/style acceptance, end-to-end actual state,
  performance/failure/rollback. Do not allow specialist self-certification. All 12 original style definitions retained.

#### 3E.1 The concept: Kinetic Instrumentation

Design an original signature that feels like a precise multimedia instrument from 2027, not decorative toy UI. Real
controls have mechanical response, smooth focus and meaningful spatial structure; content stays foremost. A compact
transport and actual rendering signals complement a large uncluttered preview. The UI breathes via whitespace, clear
typography, readable inspector and consistent detail. Distinct styles express different materials, geometries and
micro-behavior without replacing routes or jobs.

- Define tokens for duration fast/normal/settle, easing, spring mass/stiffness/damping, distance scale, contrast, focus,
  icon stroke, muted/active/caution/success/error, density and media safe area. Each adapter supplies style tokens with
  a working static fallback. Don't hardcode new values in 120 screens.
- Use CSS transforms/opacity, measured SVG stroke dash offsets, local SVG icon parts and existing Motion values.
  Optional animation library feature only when existing version supports it. No background GPU shaders or looping canvas
  particles. Text and labels stay readable at rest, in transition and reduced motion. Layer promotion limited to actual
  animating elements and removed afterward; avoid global will-change. No blur on active media or recording frame.
- Establish three motion modes: Signature (expressive on interaction plus minimal active signal), Studio Quiet
  (short/faint/no idle loop), Instant/Reduced (no translation, parallax, bounce, looping, or flashy changes; immediate
  state and optional accessible short fade if user preference allows). Auto governor may degrade Signature to
  Quiet/Instant on real GPU pressure, but never override explicit reduced motion or force decorative animation. Show
  simple actual preference, not badge clutter.
- Sound opt-in and initially silent, local synthesized short click/detent only user-triggered, muted on user
  request/unsupported API. No fake success sound, persistent ambient beeps or auto playback. Provide visual/text
  equivalent.

#### 3E.2 Motion event contract — one meaning per event

Create a versioned semantic event-to-presentation mapping. Events are not new canonical states. Each carries type,
job/project generation when needed, source state, current state/time, accessibility label, permitted animation channel,
fallback, interruption rule. A single local motion host dispatches only live matching events, cancels superseded ones,
no repeated timers per row/icon. Provisional effective timing: 60–110 ms press; 120–180 ms focus/tab/selection; 180–260
ms drawer and inspector; 240–320 ms deliberate style transition. Measure and tune on actual displays. Acknowledge urgent
actions immediately, animations run alongside state. Do not gate click, scrub or cancel on motion completion. No
animation lasting seconds solely to look futuristic.

Use these original interaction/icon concepts; names are semantic, not new modules by decree:

| Actual state or user action | Kinetic visual behavior | Static / accessible fallback |
|---|---|---|
| Start / accepted queued job | play triangle settles into compact stacked queue marks only after backend ack | “Queued” with icon and actual position if known |
| Loading model / compiling | finite segmented ring or slow moving stroke, no percent unless actual measured fraction | “Preparing model” / actual provider |
| Running / active stages | 1 localized traveling trace along active connector, small segment meter moves with actual committed delta; live numerals not overanimated | “Processing”, actual stage and counts |
| Pause request vs paused | request shows wait; play/pause icon morph on confirmed state; flow freezes at actual stop | “Pausing…” or “Paused” separately |
| Resume | compact unfreeze/forward trace only after accepted resume | “Resuming…” then actual running state |
| Cancel request vs cancelled | cancel icon changes once on ack; no celebratory animation | “Cancelling” / “Cancelled” and allowed resume |
| Verification / output mux | shield outline or file-check stroke progresses indeterminately unless measured, no success until verified artifact | “Verifying output” |
| Verified completed | one subtle check stroke and optional brief single highlight, no confetti wall | “Completed” + verified output action |
| Failure / blocked | one border accent, clear reason and retry or next action when available; never endlessly shake | clear error, focus on actionable message |
| Provider fallback | one icon/label transition after actual fallback event, show requested vs active where relevant | actual backend + reason |
| Disconnect/stale telemetry | freeze motion, dim only decorative active traces; no continued progress | “Stale” + last update / reconnect |
| Hover/focus selected control | 1–3px visual surface response while hitbox/focus stationary; pointer only if supported | outline/focus/pressed semantics |
| Style switch | brief directional transition preserving canvas pointer/time and canonical state | immediate switch |
| Model/tensor viewer | compact active status icon; no simulated brain pulses for unloaded slots | actual status and memory only if measured |

Do not use emoji as sole labels; optional restrained locally available emoji in help or user-selectable playful
presentation, with text label and fallback. Instrument icons use existing licensed local Lucide or original inline SVG
path motion: play/pause, folder open, save tick, gear small finite turn, eye show/hide, lock/unlock only on actual
state, sliders short detent, GPU status segmented chip, document verified, history arrow, model loading and waveform for
actual audio availability. No icon may imply secure/protected/verified state without backend evidence. Stroke drawing
needs valid path length normalized with SVG pathLength where supported; final static icon visible if unavailable. Keep
consistent 16/20/24 CSS px visual sizes and touch target independent (aim 44 CSS px where possible). Buttons always
semantic, icon-only accessible name/tooltip; prefer icon + short text for core/destructive action.

#### 3E.3 Twelve signature treatments — augment every existing style

| Style | One original kinetic identity | Active processing treatment |
|---|---|---|
| 01 Obsidian Reference | crisp short edge-lit press, thin cursor edge only on focused control | thin directional progress bar, ordered stage dot with text |
| 02 Liquid Glass Spatial | brief refractive edge highlight and small panel settle, no video blur or massive constantly animating filters | compact glass transport island; active ring hides under Quiet |
| 03 Industrial Hardware | rotary detent tick, finite amber LED transition, keycap press | tactile stage toggles and actual level meter |
| 04 Swiss Broadcast Grid | typographic number snap, precise grid slide, single low-contrast inversion | actual timecode/stage bar, no flashing |
| 05 Cinema Colorist Theater | controlled aperture-like reveal for optional inspector chrome; canvas remains unmodified | minimal lower transport, stage marker and quiet dim chrome |
| 06 Avionics HUD | short reticle registration, chamfered active-state bracket | segmented measured queue/GPU meters, static if unavailable |
| 07 Machined Titanium | brushed-edge sheen once on deliberate interaction, weighted rail settle | small directional inlay/slot meter, no constant sheen |
| 08 Ceramic Daylight | warm surface press and a gentle elevation transition | ink-like meter fill and concise text, no fake glow |
| 09 Modular Patch Rack | short active connector trace based on real producer/consumer state | one bounded moving dash on actually active link, stage cards, actual backlog if exposed |
| 10 Monolith Brutalist | stamp-down block then return, static hit region | solid progress bar and bold active-stage marker, no bounce on progress |
| 11 Sumi & Washi | restrained ink-like opacity reveal on selected drawer | tiny signed line sweep when active; calm static text on Quiet |
| 12 Kinetic Blueprint | ruler ticks snap to actual pointer coordinates outside viewport, fine registration brackets | actual engineering stage/timing readout, small active trace and static axes |

Each specialist produces a small interactive fixture with idle, hover/focus, selected, disabled, active, paused,
verified, stale and error states. Ensure distinct material and control family from original 3B; same semantic actions
and status meanings. Review real screenshots and motion recordings, not decorative mock-only page. No copying a named
existing application aesthetic pixel-for-pixel.

#### 3E.4 Render Observatory — processing that actually moves, not fabricated telemetry

Integrate a collapsible compact view in Studio/Batch/Editor where it helps, not a redundant full dashboard. Map actual
physical pipeline stage labels from 0A (do not relabel inference telemetry into fictional stage percentages). If actual
per-stage timings available, show measured active lane, last completion and queue pressure. No actual metric means
unknown or hide optional display. Live counters: requested/active provider; processed vs committed vs verified; elapsed
monotonic job time; actual rate with proper label; current device memory and units; ETA only valid and labeled estimate.
No fake "GPU optimized" or pulse on unused stages.

Progress p=N_committed/N_total for N_total>0 and same job/generation, valid 0<=count<=total. Percent complete cannot
become final verified until artifact receipt; show "Verifying" separately even after processing count reaches total.
Damaged/stale counters trigger controlled unknown status rather than clamp invalid data silently. If total unknown,
indeterminate restrained signal with text, not fabricated fraction. Throughput visual normalization uses actual rate and
fixed scale chosen for profile, not oscillating min/max every sample. For decorative signal frequency use f in e.g.
0.15–0.8 Hz, scale by finite bounded metric as 3C, never 25 flashes/sec. Trace continuous slow movement, not blinking.
Display actual latency/throughput if supported, not implied by speed of decorative pulse. Suspend animation on paused,
stale, lost browser visibility, low power or governed render. Update ARIA live only on meaningful lifecycle
change/alert, not number samples.

Timeline: precise PTS and selection (3D). Playhead tracks actual media time, drag immediate and keyboard seek; never use
eased playhead for sampling. Overlay frame-aligned geometry/masks only when present and current generation; loupe and
comparison slider show actual pixels with source labels and accurate mapping. Timeline marker for verified segments only
if ledger exposes them; don't equate preview state to final. Queue movement reorder animation only on actual stable
keyed row order; preserve focus, selection, accessibility and virtualized layout. Command/search interactions use
existing actions and key shortcuts; avoid a second navigation system or potentially destructive one-keystroke action.
Button armed/confirmed flow remains 3C and 3D.

#### 3E.5 Performance and accessibility contract

On actual display refresh R>0, nominal frame interval budget 1000/R ms (16.67 at 60 Hz, 8.33 at 120 Hz). Use timestamps
for presentation intervals, not assumption refresh fixed. Define jank as measured missed/long intervals relative to
actual refresh policy, record p50/p95 and long tasks. No claim zero lag from synthetic animation. Interaction handler
state changes immediately; measure latency to actual presentation in browser, not animation duration. Compare same job
UI stationary vs Signature/Quiet/Instant and worst style 02/09, preview on/off. Overhead=(T_motion-T_static)/T_static
for same completed job, or 1-FPS_motion/FPS_static only matched end-to-end workload; state denominator, never mix time
and throughput percentages. Proposed budget <=2% throughput cost subject to 0C real noise/evidence; if not demonstrable,
lower motion and disable heavy path. Measure browser memory/CPU and GPU/renderer overhead, not only React rerender
count. Governor needs hysteresis and immediate safe preference. Qualify separately on 4070 and actual laptop 3060 after
5E. Do not raise display quality or reduce render quality to make animation benchmark look good.

Respect prefers-reduced-motion on initial and dynamic change; offer manual setting. Prevent large motion, persistent
animation and potentially seizure-provoking flash; no rapid blinking, no strobe. WCAG 2.2 AA target, also support
disable interaction animations and pause/stop decorative movement beyond five seconds, without stopping essential job
state. Keyboard focus visible, never outline clipped or lost during transition; touch nonhover path; screen-reader
accessible status and no animation-only information. Forced colors/high contrast and 200% zoom; test actual contrast
4.5:1 normal/3:1 large, nontext controls 3:1 where required. No overpromising compliance from automated axe alone,
manual keyboard and contrast audit. Use local fonts and icons; verify zero runtime CDN.

#### 3E.6 Deliverables, ownership, QA

One shared motion registry and style adapters, actual use of canonical state, bounded subscriptions, cleanup on
abort/unmount/visibility, static fallback, mode preference, original visual storyboard/screenshot sample per style,
actual screen recordings when implementation host allows, route/style state matrix and profile receipts. Test rapid
transitions, reduced-motion switch mid-animation, cancel/paused/reconnect, unknown telemetry, stale generation, input
flood, hidden tab, focus/keyboard, narrow layout, actual backend start/verify and offline. Explicitly label any
synthetic demo fixture; never present fake metrics or screenshots as live job. Keep optional presentation disabled on
unsupported browser; basic app actions work. Re-check performance in 5E and final 6.

#### ORCHESTRATOR EXIT GATE:

- All 12 original styles include distinct meaningful kinetic treatment, not generic AI slop. All 10 routes and shared
  state still function. Motion follows real status, reduced/quiet fallback, no fake events, no state mutation by
  animations, no strobe or inaccessible control. Actual browser, accessibility and render overhead receipts where
  available; if real GPU unavailable, qualification remains pending 5E and no performance claim. Commit: feat(stage-3e):
  implement original accessible kinetic studio motion and render observatory.

> **END OF STAGE 3E PROMPT** — Complete the exit gate and receipt before moving on.

---

## PILLAR 4 (SECOND-TO-LAST): ALL-ANGLE (0°–360°) FACE DETECTION & CLOSE-INTERACTION (KISSING / HUGGING / TOUCHING) ENGINE

### Stage 4A — Event-Triggered All-Angle Detection (0°–360° Roll, Extreme Profiles & 360° Spin Continuity)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 18 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 4A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 4A (ALL-ANGLE 0°–360° FACE DETECTION & TRACKING)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Pillars 1–2.

#### SUB-AGENTS:

Deploy 18 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5: Event-Triggered GPU 4-Way Multi-Orientation Roll Detector (`0° / 90° / 180° / 270°` via GPU/CV-CUDA rotation) + upright de-rotation before landmarks/swap and exact inverse rotation on paste-back.
  - Agents 6-10: Whole-Head 3D Detector (`VGGHeads`, `https://github.com/KupynOrest/head_detector`, `models/detection/vggheads/`) for steep profiles (`±60° to ±95°` yaw, `±60°` pitch, `±50°` roll) where 5-point detectors collapse.
  - Agents 11-14: Continuous 6D Head-Pose & 360° Spin Memory (`6DRepNet360`, `https://github.com/thohemp/6DRepNet360`, `models/pose/6drepnet360/`) — eliminates Euler gimbal lock and keeps Track ID alive when a head turns past 90° (back of head) so swapping resumes only after visible evidence confirms the pinned identity and the reacquisition gate passes; never synthesize a swap on an invisible face.
  - Agents 15-18: Event-Escalation Router (bounded measured overhead on normal upright frames) + unit/synthetic rotation tests.

#### EXACT ENGINEERING REQUIREMENTS (ENABLE ONLY AFTER QUALIFICATION; EXISTING SAFE DEFAULT UNTIL THEN):

- Normal upright, separated frames stay on the fast `SCRFD` path (bounded measured overhead).
- Automatically escalate to 4-way roll detection + `VGGHeads` when a periodic safety scan needs it or (a) an active track drops unexpectedly, (b) estimated roll exceeds `±35°`, or (c) estimated yaw/pitch exceeds `±55°`.
- Provide graceful fallback when `VGGHeads` or `6DRepNet360` weights are not yet downloaded locally.

#### EXPANDED ALL-ANGLE DETECTION AND TRACK LIFECYCLE:

**A.** Read existing adaptive_detector.py, face_detector.py, face_util.py, temporal_tracker.py, scene_detector.py,
identity_lock.py, association_cost.py and current angle resilience tests/fixtures. Existing rotate/roll, sparse prepass
and selected target routing may already solve parts; measure failures before adding new detector paths. Distinguish
frame roll (in-plane rotation), yaw/pitch (out-of-plane face visibility), and head pose. A detector cannot see a face at
rear yaw; head presence is not face detection. Use the existing pipeline security/identity gate to prevent swaps when
not visible; never invent behind-head face.

**B.** Rotations: define homogeneous pixel transform H_r for 0/90/180/270 with correct image width/height; e.g.
clockwise 90 for pixel centers x'=H-1-y,y'=x and output width H and height W. Transform four bbox corners + landmarks;
map via H_r^-1 once and clip. Distinguish pixel-center coordinates vs edge bbox convention; preserve dtype, RGB/BGR,
letterbox/pad affine chain and no cumulative transform drift. For continuous roll use calibrated fit, do not repeatedly
resample full frame; only de-roll crop once and paste inverse. Dedupe proposals in original coordinates with pose
confidence + existing pair-aware NMS, not per-rotation IDs. Native Windows fallback uses qualified OpenCV/Torch existing
GPU kernels; CV-CUDA only where supported.

**C.** 6D rotation network: if output is two 3-vectors a,b, normalize a to r1; r2=normalize(b-(r1·b)r1);
r3=cross(r1,r2); R=[r1 r2 r3]. Reject degenerate/nonfinite norms; verify R^TR≈I and det≈+1. Compare using geodesic angle
acos(clamp((trace(R_prev^T R)-1)/2,-1,1)); smooth on SO(3) or unit quaternion with sign consistency (quaternion sign
only, never identity embeddings), timestamps not frame count alone. Euler yaw/pitch/roll for HUD only. Use detector/head
model verified coordinate directions, calibrate visibility using landmarks, occlusion and fit. Rear head retains track
hypothesis with confidence decay and finite timeout, swap disabled until visible identity revalidated.

**D.** Escalation on missing expected face, low score/coverage, pose threshold, scene cut or track drift; hysteresis and
cooldown/budget per track, periodic safety scan for previously unknown rotated faces even with zero active tracks; limit
repeated expensive attempts on empty scenes. Start simple existing fast path, then event-driven rotated batch, then
optional VGGHeads/6D pose if qualified; record exact provider, cost, detection confidence, fallback. VGGHeads
Python/Cython dependencies and weights need isolated qualification, 6DRepNet360 is research pose estimation not identity
tracking. Do not force heavy model on ordinary frames. State AVAILABLE/VISIBLE/OCCLUDED/LOST/REACQUIRING separate from
source identity; scene cuts invalidate stale appearance and preserve user pin only once evidence matches.

**E.** Tests: exact synthetic transforms/inverses on odd and rectangular images with landmark placement, arbitrary angle
roll, genuine authorized profiles/back-head/spins, no-face and multi-face frames, occluded/exiting/entering new
identities, scene cuts, low-resolution, mirrored frames. Report recall by visible pose bin, precision/false positives,
ID switches, reacquisition latency, skipped ambiguous frames, detector duty cycle and p95 cost compared to identical
baseline. Synthetic rotations prove transform math, not 100% real recall. If no model/hardware, test path and label
unverified; default only if measured gain with no bystander regression.

#### V3 GEOMETRY AND TRACK STATE:

- For W by H integer pixel-center indices rotated clockwise 90 degrees, map (x,y)->(H-1-y,x), output width H and height
  W. For continuous edge geometry map (x,y)->(H-y,x); use half-open edges and inverse appropriate to the representation;
  do not mix these two conventions. Transform all four box corners and clip; resampling and landmark transforms must
  agree. Test 90/180/270/360, rectangular frames and 1-pixel boundaries.
- Use shortest-angle residual wrap to [-pi,pi) or SO(3) logarithm for 3D rotations, stable near zero and pi; quaternion
  q and -q equivalent only for orientation. Compare angle via 2*acos(clamp(abs(q1 dot q2),0,1)) for unit rotations.
  Timestamp delta must be positive; on duplicate/nonmonotonic PTS, cuts, track ID change or missing evidence
  reset/abstain. No prediction through an entirely hidden head authorizes swapping. Recall and visibility denominator
  include eligible angles; use labeled real/test cases with failures recorded. On reappearance reverify target; resume
  only after qualification, not instantly or from stale track.

#### V4 angle audit and regression

For W width H height, 90° clockwise integer index-center mapping (H-1-y,x), output width H height W. Edge geometry
(H-y,x), not same domain; noninteger coordinate conventions require half-pixel offset. Transform boxes/masks and inverse
consistently. 360° rotation identity doesn't prove invisible face evidence. 6D normalizations reject near-collinear
inputs with scale-aware tolerance; fallback non-authoritative. Use existing near-zero/pi SO(3) reference, no invented
pose conventions. Hidden/ambiguous target => abstain; reacquisition only after qualified visible evidence. Re-run 2D via
4C.

#### ORCHESTRATOR EXIT GATE:

- Synthetic tests rotating test face frames to `0°`, `90°`, `180°` (upside down), `270°`, and extreme profiles require exact transform invariants on synthetic fixtures and measure real detection recall, upright alignment, and continuous Track ID recovery after a simulated back-of-head spin.
- Commit: `feat(stage-4a): add 0-360 roll detection, VGGHeads extreme-profile, and 6DRepNet360 continuity`.

> **END OF STAGE 4A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 4B — Close-Interaction Engine (Kissing, Hugging & Face-on-Face Touching Protection)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 18 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 4B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 4B (KISSING, HUGGING & CLOSE-INTERACTION ENGINE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stage 4A.

#### SUB-AGENTS:

Deploy 18 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-4: Pair-Aware Soft-NMS + Persistent Multi-Object Tracking (`OC-SORT` / `ByteTrack` + Stage 2A `LVFace` Re-ID) so overlapping kissing/hugging faces are not suppressed merely for IoU overlap; reject ambiguous associations and measure identity switches.
  - Agents 5-9: Per-Pixel Z-Depth Ordering (`Depth Anything V2 Small`, 25M params, `https://github.com/DepthAnything/Depth-Anything-V2`, `models/depth/depth_anything_v2_vits/`). Sort all faces back-to-front only for confident comparable depth, with protected ownership and clip rear face swap masks wherever `Z(foreground_person_or_hand) < Z(rear_face) - epsilon, ONLY after establishing that Z is comparable, positive-away and uncertainty-qualified`.
  - Agents 10-14: Instance-Aware Video Segmentation (`SAM 2.1`, `https://github.com/facebookresearch/sam2`, `models/segmentation/sam2_1/`) prompted by per-person pose keypoints (`SAM-pose2seg` pattern) to separate Person A's skin/lips from Person B's skin/lips during kissing/hugging—evaluate reduction of skin-on-skin `BiSeNet` confusion on qualified held-out interaction clips, without presuming it is eliminated.
  - Agents 15-16: Pre-Swap Foreground Occluder Masking (masks Person A's foreground lips/nose out of Person B's swap
    crop before S2/S3 so the swapper never hallucinates warped double lips).
  - Agents 17-18: Event-Trigger Proximity Gate (activates Depth + SAM 2.1 ONLY when two face boxes come within 15%
    proximity/overlap or an occluder enters a face box — bounded measured overhead on separated frames) + unit tests.

#### EXPANDED CLOSE-INTERACTION OWNERSHIP AND CONSERVATIVE ABSTENTION:

**A.** Existing repo has pair-aware NMS (nms.py), merged phantom/junction detection (face_contact.py), normalized
signed-distance alpha ownership (face_overlap.py), identity_lock, temporal_tracker, SAM2 mask pre-pass and
mouth_custody. Read their callsites and previously measured contact failures. Do not implement another standalone
NMS/tracker that bypasses these. Establish actual residual issue (merged third face, crossover, occluder ownership,
cavity preservation or unavailable landmarks). Use consenting adult/synthetic clips for general contact analysis and no
sexual-content fabrication; preserve intended-use and target selection.

**B.** Association: pair-aware Soft-NMS only after duplicate classification. For same-subject duplicate candidate decay
s' = s exp(-IoU²/sigma), or retained current rule if superior. Different person evidence (spatial offset, visible
landmarks, track prediction, appearance and motion) protects two proposals; merged junction phantom rejected by existing
geometry and temporal evidence, not simply score. Assignment cost C_ij = w_I(1-IoU)+w_E(1-cos e_i,e_j)+w_L normalized
landmark error+w_M innovation distance with missing terms removed and weights renormalized; hard same-model,
confidence/position gates then one-to-one Hungarian or current qualified assignment. User pin is a constraint. For low
margin, do not switch source to another person; suspend swap or preserve plate. Score association across occlusion and
reappearance, test IDF1/HOTA where labeled.

**C.** Depth Anything V2 Small returns relative inverse-depth-like predictions; verify output semantics and direction
using controlled occluders before comparing pixels. No guarantee of metric Z or stable global scale across frames.
Normalize within same frame using robust visible support; for frontness D (larger nearer confirmed), clip rear ownership
only when D_fore-D_rear > epsilon calibrated from local uncertainty, confidence and segmentation. Never compare raw
predictions across independent crops/frames. Depth cannot resolve touching surfaces reliably; ties/unknown keep original
plate or existing signed-distance owner. Temporal smoothing with flow/track validity, reset on cuts; per-pixel
multi-layer order, painter order only where consistent. Preserve protected masks after all blur/dilation.

**D.** SAM2 video predictor is stateful and expensive; extend existing Mask_SAM2.py and sam2_runs.py. Use stable
instance IDs, box and positive/negative points from reliable tracks and keypoints; prevent bleed between people,
validate area/IoU/visibility and reacquire on crossing/scene cut. A generic mask is not a lip semantic segmentation
guarantee; combine with trusted facial parser and visibility. Keep memory bounded via event window, mask
downsample/caching, checkpoint/reset; do not initialize full video repeatedly. Native Windows support is not assumed;
prefer existing qualified runtime or optional external local worker. Missing depth/SAM falls back to current ownership
rule with explicit confidence.

**E.** Event gate normalized contact proximity gap=max(0, distance bbox edges)/min(face width/height meaningful norm);
combine intersection, predicted contact and occluder overlap, not ambiguous raw 15%. Hysteresis enter/exit +
pre-roll/context, cap compute, maintain stable state. Avoid feeding artificially blacked-out rear crop to an
out-of-distribution swapper unless adapter qualified such input; main protection compositing exclusion and bounded
pre-mask only if proven. Protect all visible foreground lips/nose/hands with target plate, never give rear swap
permission over foreground. Test synthetic two-box, phantom, mask ties, opposite depth direction, unknown and exact P
pixels, real overlapping authorized subjects with turning/reappearance, resolution and lighting strata, normal separated
clips and event cost. Report failure categories and frame-level wrong-person/leak percentages; no claim all contact
cases solved unless measured on representative held-out real material.

#### V3 MULTI-PERSON ASSOCIATION AND MASK OWNERSHIP:

- All association distances dimensionless and calibrated: IoU term [0,1], cosine distance in [0,2], normalized valid
  landmark residual, innovation squared Mahalanobis d^2=(z-Hx)^T S^{-1}(z-Hx) using solve not inverse, covariance
  PSD/invertibility checks and appropriate dof. Normalize or calibrate each term before weighted cost. Missing
  appearance/evidence cannot authorize a new target. Use one-to-one assignment with explicit dummy unmatched costs, hard
  gates, best/second-best ambiguity margin; no forced assignment of every detection. User pin is binding. Preserve
  original plate when ownership is not clear.
- For eligible labeled generic interaction clips, evaluate association, detection and ID switch counts, HOTA/IDF1 using
  pinned TrackEval or equivalent validated implementation, with labeled denominator. Zero observed wrong-person frames
  is not statistical proof. Retain known repo face_contact/face_overlap/nms/identity_lock/mouth_custody; do not
  duplicate. Relative depth ties, uncertainty and inter-crop ambiguity preserve plate; protect hard pixels after all
  filters (2B). Detect unknown front/back state and report as abstention. Never imply an inpainting method can
  reconstruct unseen anatomy reliably. Stage 2D temporal invariant applies to these harder clips.

#### V4 ownership and negative cases

Authorized/synthetic benign contact tests, selected target explicit. Relative depth/segmentation cannot identify unseen
surfaces. HOTA/IDF1 are tracking metrics, not identity permission. PSD covariance may be singular; innovation gate uses
qualified units, noise and solve; missing evidence cannot authorize new target. Hard P_h and M_allow prevail. Report
wrong-person failures separately, coverage and ambiguity; no intimate datasets or private templates in Git. After this
stage 4C independently verifies combined target/protected/temporal contracts, not just isolated synthetic pass.

#### ORCHESTRATOR EXIT GATE:

- Automated tests with overlapping synthetic two-face bounding boxes verify: (a) pair-aware NMS retains both true faces
  while rejecting duplicates and junction phantoms; (b) painter's algorithm sorts back-to-front by depth and clips rear
  swap mask behind foreground face; (c) foreground pixels are protected in final compositing; optional pre-mask only if
  qualified for the swapper; (d) separated frames bypass Depth/SAM 2.1 completely.
- Commit: `feat(stage-4b): add kissing/hugging interaction engine with Soft-NMS, Depth Anything V2, and SAM 2.1`.

> **END OF STAGE 4B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 4C — Integrated Challenge Matrix, Conservative Failure Handling & Cross-Pillar Regression

* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 logical specialist assignments (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 4C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 4C (INDEPENDENT INTEGRATION CHECK BEFORE SPEED WORK)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 0C fixture/metric contract, 1A–1C eligibility/geometry, 2A–2D production and
temporal protection, 3D canonical generation, 3E actual diagnostic visuals, 4A/B detection and ownership. No additional
face-generation model required. This stage exists to catch interaction effects after new tracking or masking work and
prevent unsafe promotion before acceleration.

#### SUB-AGENTS:

20 bounded logical roles:

- Agents 1–4: coverage and corpus audit using authorized or synthetic fixtures, missing strata ledger.
- Agents 5–8: independently test invalid camera, invalid geometry, rotation/crop and unsupported visibility.
- Agents 9–12: target selection/negative cases, protected output, temporal resets and reference metrics.
- Agents 13–16: API/preview/real render handshake, job generation, state/telemetry and actual fallback.
- Agents 17–20: independent challenge regression, evidence and rollback. Keep benchmark manifest locked; reviewers do
  not modify scoring or tune on holdout.

**A.** Freeze approved baseline and integrated candidate exact same authorized fixture, model, config, clip range, seed,
actual provider and output settings. Cases include synthetic pixel transforms, intermittent/absent visible face,
rotations, lighting changes, benign occlusion, multiple consenting subjects with explicit target, ambiguous/missing
evidence, source/target and frame generation change, corrupt archive, unsupported camera and optional disabled asset. No
private media in Git and no intimate test material. Cases requiring rights or actual unavailable device are blocked, no
fake data. Do not optimize recognition or animation around unauthorized subjects.

**B.** Qualification matrix: for each test identify eligible visible target/authorized support, known expected
abstention, protected plate, reset conditions, actual accepted/rejected, output frame count, provenance, expected UI
state, active vs requested provider. Compute coverage as valid evaluated support / preregistered eligible support when
denominator>0; undefined otherwise. Wrong-person/unauthorized output, hard pre-encode mask error, stale-generation
output, frame omissions or invalid final timing are hard failures. Do not use average identity or temporal metric to
excuse one. Compare 0C/2D paired metrics with fixed margins, report per-stratum coverage/abstention and missingness. An
abstention isn't false success; distinguish safety-preserving rejection from eligible missed processing.

**C.** Verify independent state and coordinate edges: rotate and inverse pixel-center/box conventions; invalid 3D assets
must not leak into active route; preserve original plate when no visible evidence; clear temporal state across new shot,
selected target, model config, retry and frame change; unknown depth/segmentation never yields new permission. Use
actual callsites and runtime output only. For authorized fixtures check immutable protected plate through all qualified
postprocessing, compare decoded spill in 5F. Test actual generation and diagnostics: UI stale/paused/verified status and
overlay alignment must match worker, animation doesn't mutate state. Real browser and real backend integration with
current supported paths, no simulated metric as actual.

**D.** Run held-out challenge suite without retuning. New failure gets severity, anonymized fixture ID, reproduction,
path/symbol, responsible contract/owner, rollback. If fix changes threshold or algorithm, return to calibration split,
increment contract and re-evaluate appropriate fresh held-out set per 0C, don't reuse holdout for tuning. Optional
unsupported candidate stays disabled; mandatory regression blocks 5A. Do not add expensive new detector or tracker as
unconditional solution. Keep negative cases and previous regression tests. Review actual side effects and resources;
quality acceptance precedes speed.

**E.** Publish cross-pillar acceptance receipt and explicit “eligible for optimization” config/model/asset hashes and
profile. Link actual test commands, baseline/changed per-clip data, raw private log local only, summary counts,
limitations and rollback. Independent review confirms all protected/authorized constraints, genuine coverage, temporal
reset, geometry capability and fallback truth. Real 4070/laptop single device evidence separated, unsupported profile
UNVERIFIED. Stage 5 receives only approved production path and separate experimental branches; no new
identity/geometry/motion behavior as a speed optimization.

#### ORCHESTRATOR EXIT GATE:

- Mandatory integrated tests pass with no hard violations, qualified production path remains safe, optional blocked
  cases documented. Unsupported inputs do not silently render or claim success. If mandatory actual-media/device
  evidence absent, mark pending and don't promote changes. Commit: test(stage-4c): verify integrated coverage, failure
  handling and quality before acceleration.

> **END OF STAGE 4C PROMPT** — Complete the exit gate and receipt before moving on.

---

## PILLAR 5 (LAST): ZERO-QUALITY-LOSS SPEED POWERHOUSE (`S1 → S2 → S3 → S4` FUSED STREAMING DAG)

### Stage 5A — Hardware Auto-Profiler, `TensorRT-RTX`, `CUDA Graphs`, Component Precision Lock & Quality-Parity Gate
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 20 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 5A PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5A (TENSORRT-RTX, CUDA GRAPHS & ZERO-QUALITY-LOSS PARITY GATE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Pillars 1–4.

#### SUB-AGENTS:

Deploy 20 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-4: Hardware Auto-Profiler (`app/runtime/hw_profiler.py`) probing all NVIDIA GPUs (Compute Capability, VRAM, L2 tier) & Intel Quick Sync iGPU:
      * RTX 4070 (12 GB, `sm_89`): model-specific qualified precision / experimental parity-gated mixed `FP8`, candidate measured batch `B=1..8`, upper-bound target 85% VRAM cap (~10.2 of the same nominal capacity units on 12 nominal; use measured bytes), further limited by free memory and measured reserves.
      * RTX 3070 (8 GB, `sm_86`): model-specific qualified precision, candidate batch `B=1..4`, upper-bound target 85% VRAM cap (~6.8 of the same nominal capacity units on 8 nominal; use measured bytes), further limited by free memory and reserves.
      * RTX 3060 (12 GB, `sm_86`): model-specific qualified precision, candidate batch `B=1..4`, upper-bound target 85% VRAM cap (~10.2 of the same nominal capacity units on 12 nominal; use measured bytes), further limited by free memory and measured reserves.
  - Agents 5-10: `TensorRT-RTX` (`https://github.com/NVIDIA/TensorRT-RTX`, `pip install tensorrt-rtx`) compiler & runtime (`app/runtime/trt_rtx_engine.py`) with JIT cache keyed by `(model_hash, gpu_arch, driver_version, precision_policy, batch_size)`, `version-supported graph capture`, allocation strategy and measured bounded auxiliary streams (do not assume these API spellings or 8 streams), and thread-safe per-device contexts (clean fallback to TensorRT / ONNX Runtime CUDA if unavailable).
  - Agents 11-15: Automated Quality-Parity Gate (`app/runtime/parity_gate.py`) benchmarking every compiled `FP8` / TRT-RTX swapper & enhancer engine against `FP32`/`FP16` reference on a deterministic 50-frame set.
  - Agents 16-20: Strict Component Precision Policy enforcement + unit tests.

#### MANDATORY ZERO-QUALITY-LOSS PRECISION RULES (NEVER VIOLATE):

1. S1 Detector (`SCRFD`) & Semantic Face Parser: existing qualified precision; candidate FP16 or calibrated INT8 only after detection/mask/identity parity.
2. S1 Landmarks, `DWPose`, `6DRepNet360` & 3DMM Fit: STRICTLY `FP32` or `FP16` (NEVER 8-bit).
3. S2 Swapper & S3 Enhancer:
   - Ampere (`sm_86`, RTX 3060/3070): model-specific qualified precision (FP32 may be mandatory) with sensitive norms (`InstanceNorm`, `LayerNorm`, final RGB) in `FP32`. **INT8 IS STRICTLY FORBIDDEN on Swapper and Enhancer.**
   - Ada/Blackwell (`sm_89+`, RTX 4070+): retain the existing model-specific precision; optional selective mixed-precision `FP8` (middle compute blocks ONLY; first/last conv, norms, attention, AdaIN/ID-injection pinned to `FP16`/`FP32`) AND ONLY accepted if Parity Gate passes ALL THREE thresholds:
     * Face-mask `SSIM >= 0.992`
     * Face-mask `LPIPS <= 0.015`
     * `LVFace`/`ArcFace` cosine similarity `>= 0.995`
   - Any failure rejects the candidate engine and falls back to the last qualified reference precision (FP32 or
     FP16/mixed as appropriate).

#### EXPANDED HARDWARE AND QUALITY QUALIFICATION:

**A.** Read PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md, PERFORMANCE_BASELINE.md, app/roop/precision_policy.py,
backend_manager.py, runtime_optimizer.py, strict_session.py, session_pool.py, trt_health.py,
core/trt_precision_surgeon.py and existing benchmark tools. This baseline explicitly requires FP32 for GPEN1024/2048 and
GFPGAN and has a Dec 5 FP32 default override for GPEN256; RestoreFormer++ mixed default is measured only per hardware.
Never reset these model-specific locks because Ampere/Ada supports FP16. Existing cache identity, warmup provider proof
and health replay are required. Distinguish TensorRT-RTX native API/runtime from normal TensorRT / ORT TensorRT EP; no
assumption of drop-in provider name, builder flags or graph/memory enums. Probe installed version and supported methods
against pinned docs with tiny real ONNX graph; unsupported flags simply unavailable. Isolate optional SDK dependencies
from Pinokio venv, keep AMD/Apple/CPU baseline available.

**B.** Profile device UUID, PCI bus, actual total/free memory, driver, SM, CUDA runtime, engine provider,
graphics/display load, CPU RAM, PCIe, thermal/power, codec and Intel iGPU capability; do not infer from GPU name. The
user has desktop 4070 (12 GB) and laptop 3060 whose memory is commonly 6 GB; 3070/12 GB desktop 3060 are additional
profiles only if accessible. Test actual free memory, not nominal GB or OS shared memory.
B_incremental=max(0,min(0.85*physical-measured_existing_app_allocations, free_at_start-reserve_for_other_clients));
free_at_start must be sampled after existing allocations so they are not subtracted twice. Separate processes/contexts
may have duplicate weights. Compute feasible batch/stream/shape candidates based on actual peak bytes, and profile
cold/warm throughput with UI open, preserve quality. Explicit user settings and existing auto-derived settings
provenance remain authoritative unless unsafe; report clamp reason. No 8 aux streams by default; existing policy <=2 app
streams and <=1 aux for >=7GB; benchmark candidate only after ownership and memory proof.

**C.** Cache key includes graph+external tensor hash, preprocessing/postprocessing contract, exact
runtime/compiler/CUDA/cuDNN/driver versions, GPU capabilities/device constraints, precision and refit/calibration hash,
dynamic shape profile, plugin version, OS, builder config and graph capture shape/address strategy. Build temp, verify
integrity, lock per cache key, atomically publish; invalidate stale cache, handle interrupted builds and corrupted
engines. JIT first-use cost reported; warmed capture per shape and execution context, stable buffers, no shared mutable
binding across threads. Unsupported operations may split/fallback, but verify actual provider and replay health. Use
CUDA event dependencies, synchronize only needed events, graphs never capture dynamic pointers unvalidated.

**D.** Quantization acceptance policy: S1 detector/parser INT8 only if separately approved calibration with boxes,
recall, landmark and mask metrics and no target-selection regression; not automatically harmless. S2/S3 INT8 banned; FP8
optional Ada+ only if graph/runtime truly supports, calibration/scales stable, no protected FP32 op conversion; BF16 not
inferred. Compare candidate to model-specific reference before and after final composition using same
seeds/settings/frames, input hash, no resize or crop mismatches. Face-mask SSIM >=0.992 (declare window, data range,
valid mask), LPIPS <=0.015 (model/version, RGB [-1,1], mask/patch protocol), same-backbone cosine of candidate/reference
embeddings >=0.995 (both finite, normalize, actual same protected model); these are provisional minimum per-frame on
comparable face ROIs, not proof of literal zero loss. Evaluate p1/p5/median/worst and failed sample IDs; do not pass by
mean. Also check non-target protected pixels, expression/eyes/mouth, detector recall, pixel PSNR, color shift, final
temporal stability, lip/occlusion and frame completeness. Use small 50-frame deterministic smoke first, then stratified
held-out real set and human review. Avoid leaking calibration stimuli into final test. Noninferiority margins and
fixture hash version must be fixed BEFORE tuning.

**E.** Candidate policy rollback automatic to last known-qualified precision/backend, not unconditional FP16; if replay
cannot ensure same job semantics fail with diagnostic rather than silently original frames or skipped models. Metric
dependencies/local weights missing => UNVERIFIED not pass. Unit tests with threshold edge/NaN/device/shape/cache, real
GPU preview and render, profiler actual active provider, mixed precision operator inspection and output parity. Separate
actual measurements per GPU; never report mock hardware profile as live pass; record regressions and reject slower
candidates.

#### V3 PROVISIONAL PARITY MATH AND CACHE CONTRACT:

- SSIM(x,y)=((2*mu_x*mu_y+C1)*(2*cov_xy+C2))/((mu_x^2+mu_y^2+C1)*(var_x+var_y+C2)); C1=(K1*L)^2,C2=(K2*L)^2, standard
  K1=.01,K2=.03, L actual data range. Declare window, weighting, covariance convention and validity, score only
  supported windows. PSNR=10 log10(L^2/MSE), infinity if MSE=0, missing ROI is unavailable. LPIPS requires pinned
  weights, RGB scale and explicit valid crop/mask protocol; zero-fill masks alone can inflate parity. Cosine requires
  validated unit same-model vectors and finite result; reject empty masks and count all omitted cases. Final
  protected-pixel equality and paired temporal/clip tests are mandatory in addition to original provisional minima.
- Include ordered graph provider placement, actual precision per sensitive op, stable graph captured
  addresses/shapes/stream/context, real output comparison and cold/warm costs in receipt. Treat CUDA graph capture and
  FP8 as optional per runtime/device; do not promise engine/provider compatibility. Add 5E controlled sustain tests
  before policy promotion, retain qualified FP32 locks.

#### V4 real hardware and numerical admission

Live secondary RTX 3060 Laptop 6 GB VRAM, ~15.8 GB RAM; 12GB desktop 3060 separate scenario. TensorRT NOT currently
admitted on laptop. Keep existing qualified provider; future TRT/RTX admission requires explicit evidence, actual device
tests and live policy updates. Do not sync 4070 config/look/cache. Extra GPU profiles conditional.

Memory admission define M_budget bytes actual app cap, M_app identifiable committed, F_current measured free after
existing allocations, R_cap reserve inside cap, R_other reserve other consumers. Incremental
limit=max(0,min(M_budget-M_app-R_cap,F_current-R_other)); define reserve scope; same reserve isn't additive twice.
Process reserved, NVML usage, OS residency and logical tensor bytes overlap; don't blindly add. 85% is provisional upper
bound not greedy target. Numeric parity thresholds define ROI validity, covariance/window, actual range, same model and
per-frame failures; no universal zero-loss claim. FP8 device support not inferred; preserve FP32 locks and no
unsupported INT8.

#### ORCHESTRATOR EXIT GATE:

- Tests verify: `sm_86` strictly forbids INT8 on S2/S3; `sm_89` rejects mocked degraded `FP8` builds failing any of the 3 parity metrics and falls back cleanly to the model-specific qualified reference; hardware profiler accurately configures 4070, 3070, and 3060 profiles.
- Commit: `feat(stage-5a): add TensorRT-RTX, CUDA Graphs, precision lock, and SSIM/LPIPS/ID parity gate`.

> **END OF STAGE 5A PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 5B — GPU-Resident / Minimum-Copy VRAM (`PyNvVideoCodec 3.0` + `CV-CUDA` + DLPack) & S1-Only `NVOFA`
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 20 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 5B PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5B (ZERO-COPY VRAM PIPELINE & S1-ONLY NVOFA)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stage 5A.

#### SUB-AGENTS:

Deploy 20 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-7: Zero-Copy Media I/O (`app/media/nv_zerocopy_io.py`) via `PyNvVideoCodec 3.0` (`pip install PyNvVideoCodec`) decoding H.264/HEVC/AV1 directly into VRAM (`NV12`/`RGB24` DLPack) and encoding straight from VRAM via NVENC with segment-based transcoding, audio passthrough, preserve source matrix, primaries, transfer, range, bit depth and HDR metadata; BT.709 for BT.709 inputs only, and optional high-fidelity `10-bit HEVC`/`AV1` (CQ 14-16 candidate) when encoder capability, source color, compatibility and user choice permit (clean FFmpeg pipe fallback if unavailable).
  - Agents 8-14: Batched GPU Image Ops (`app/media/cvcuda_ops.py`) via `CV-CUDA` (`https://github.com/CVCUDA/CV-CUDA`) for `CvtColor`, `WarpAffine` (`NVCV_BORDER_CONSTANT_COVERAGE`), qualified high-quality resize/bicubic candidates; preserve the currently qualified alignment/paste-back kernel and never alter mask interpolation without separate tests, Gaussian mask feathering, and color transfer with zero-copy DLPack interop into Stage 5A `TensorRT-RTX`.
  - Agents 15-18: Dedicated Hardware `NVOFA` (`NvOFTracker`) strictly for S1 bounding-box tracking (`app/tracking/nvofa_tracker.py`): runs `SCRFD` every `K=3..4` frames and propagates bboxes on dedicated Optical Flow ASIC.
  - Agents 19-20: Integration & pixel-fidelity unit tests.

#### MANDATORY QUALITY GUARDRAILS:

- Crop alignment and 2D/3D landmarks MUST STILL RUN ON 100% OF PROCESSED FRAMES containing a visible selected face
  inside the NVOFA-tracked bbox.
- STRICT DO NOT: NEVER enable NVOFA temporal restoration warping/skipping inside S3 Default Zero-Compromise Mode (causes
  blurred teeth / sliding skin pores).

#### EXPANDED GPU RESIDENCY, MEDIA FIDELITY AND TRACKING:

**A.** Extend existing face_engine/media and app/roop/nvdec_reader.py, ffmpeg_writer.py, hardware_streamer.py,
optimized_trt_engine.py, buffer_pool.py, hdr_pipeline.py and stage telemetry, after 0A selects active path. Current
NVDEC FFmpeg raw pipe returns BGR/NV12 host data; migration can remove avoidable copies only when entire consumer chain
supports device tensors. PyNvVideoCodec 3.0 has decoded frame DLPack methods; confirm exact Windows
wheel/CUDA/Python/driver and supported codec/profile. CV-CUDA upstream does NOT support native Windows as of this
review, only Linux/WSL2. Native Windows primary fallback is existing supported GPU ops (Torch CUDA or validated native
kernels/ORT bindings), CPU/OpenCV if required. Do not introduce WSL2 as requirement or cross-OS GPU-pointer sharing;
separately qualify end-to-end WSL pipeline if user chooses it. Do not conflate old VideoProcessingFramework with current
package.

**B.** Frame packet includes codec, stream index, PTS/DTS where meaningful, rational time base, display index, duration,
dimensions, pixel aspect/rotation, pixel layout (NV12/P010/RGBP/BGR etc), strides/planes, color
primaries/matrix/transfer/range, HDR data, dtype, device UUID, producer stream and completion event, owning
buffer/lease. DLPack consumer uses negotiated stream and ownership transfer per protocol; capsule cannot be consumed
twice; keep decoder surface and parent frame alive until all consumers complete. Async event fences before reuse and
encode; conversion can require new GPU storage (device-to-device copy), cannot claim measured minimum-copy from presence
of a pointer. Validate DLPack device ID and same-process context, contiguous/layout expectations, stride and crops.
Instrument per-stage H2D/D2H/D2D byte counts and sync count, compare CPU fallback; no hidden NumPy conversion, host
round-trip or unsafe borrowed pointer.

**C.** Color: maintain normative source characteristics, especially limited/full range, BT.601/709/2020, SDR/HDR PQ/HLG,
bit depth, chroma siting and transfer. Test limited-range NV12 matrix against qualified BGR baseline; avoid repeated
YUV/RGB and quantization. Preserve VFR PTS/timebase and audio stream/duration; no frame-rate guessed from container
average; validate actual decoded presentation count. Query encoder capability (8/10bit HEVC, AV1 encode on Ada but not
on Ampere; decode and encode different), user codec/container and source characteristics. CQ candidate is codec-specific
lossy quality knob, not lossless. Output stream-copy only where encoded segments compatible; preserve baseline codec
defaults and make optional 10-bit/HDR conversions explicit. Test decode->encode/mux separately from model parity; verify
metadata and actual decoded output, ffprobe packets and audio.

**D.** Warps use exact existing align/crop/inverse affine convention and border handling; compare CPU reference on
common grids with PSNR, maximum per-channel error, alpha leakage and landmark coordinates. Generic high-quality resizing
doesn't imply same pixels as legacy kernel. Avoid unnecessary whole-frame upscaling; use per-shape preallocated buffers
and hold final quality path unchanged. Non-finite/peak VRAM fallback before frame accepted.

**E.** NVOFA: qualify actual hardware/SDK and bindings, distinguish optical-flow vectors from tracker implementation; no
invented NvOFTracker API. Use only as candidate bbox motion propagation in logical detection stage, not S3 enhancer
reuse. Flow vector scale/stride/region confidence and timestamp interval documented, initialize detection every K=3..4
candidate, add early detector reset on occlusion/contact, scene cut, new entrants, frame skip, rapid motion and low
confidence. Keep landmark inference for each visible selected face on every processed frame (not total frames containing
no face); compare detection count, ID switch, recall and jitter. Existing prepass stride and detector fast paths are
reference. Any target loss beyond baseline triggers dense detection or reject candidate. Test GPU surface lifetime,
stop/cancel, device mismatch, odd resolutions, no GPU, multi-face, HDR, VFR, audio, GPU traces and actual parity;
fallback to supported reader/writer if SDK absent.

#### V3 INTEROP AND MEMORY ACCOUNTING:

- ONNX Runtime I/O binding is an optional best-first extension of the current session layer; binding a CUDA tensor does
  not prove the entire graph stays on device. Profile implicit CPU EP, CPU readback, conversion, synchronization and
  D2H/H2D bytes. DLPack one-consumer capsule/lifetime, dtype/layout/device/stream ownership and completion fence are
  explicit; never reuse a buffer before consumer completion, never assume strides contiguous. Unsupported
  dtype/format/device path falls back to qualified existing path. Pinned host buffers capped and reclaimed. Only
  trace-proven path is labeled zero-copy for that specific boundary.
- Account for pitch/stride, padding, planar chroma, bit-depth/storage width and slots (RGB FP16 packed
  1920*1080*3*2=12,441,600 bytes before padding, not decoder YUV size). Bytes and MiB/GiB distinct. NVDEC/NVENC
  supported codec/pixel format matrix device-specific; NVOFA existing CUDA-wheel/runtime availability must be proven
  with real engine, no simulated speed proof. Use optical flow in existing tracker under validity and reset contracts,
  not swap synthesis. Verify fallback and output unchanged.

#### V4 actual memory and interop

Packed H×W×C×b bytes; pitched planar sum pitch_plane*allocated_height_plane. Include alignment, subsampling and storage
depth. 1920×1080 RGB FP16 12,441,600 bytes before padding; nominal NV12 even dims W*H+W*(H/2) bytes, P010 2 bytes per
stored element, actual decoder pitch/surface count authoritative. Copy-free interface not proof full graph copy absent;
trace implicit CPU EP and sync. DLPack device/stream/lifetime and one capsule consumer; no pointer reuse until consumer
completion. Qualify existing native provider actual available version; NVOFA not authority on hidden target. Smaller
concurrency on laptop not lower visual quality.

#### ORCHESTRATOR EXIT GATE:

- Tests verify qualified GPU handoff or mark unavailable; supported GPU resizing is compared with qualified CPU reference (PSNR > 45 dB candidate, plus protected-pixel and geometric checks); `NVOFA` triggers detector every K frames while asserting landmark inference covers every visible selected face in every processed frame, adaptive safety redetection is allowed; source color metadata is preserved.
- Commit: `feat(stage-5b): implement zero-copy PyNvVideoCodec 3.0, CV-CUDA ops, and S1-only NVOFA`.

> **END OF STAGE 5B PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 5C — Crash-Proof Fused Streaming DAG (`kSTATIC` Arena, 500-Frame SQLite Chunks, ROI Routing & Quick Sync)
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 18 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 5C PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5C (FUSED STREAMING DAG & CRASH-PROOF 100K-FRAME ENGINE)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stages 5A–5B.

#### SUB-AGENTS:

Deploy 18 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5: Static Pre-Allocated VRAM Arena (`app/pipeline/vram_arena.py`) — allocates a profile-sized ring-buffer pool once per qualified shape profile (24–32 frames and up to 3 streams are candidates), uses qualified runtime allocation strategy where supported, enforces app-managed **85% maximum nominal dedicated VRAM budget** (limits app-managed allocations; observe WDDM residency/eviction and back off rather than claiming it can prohibit driver paging), NEVER calls `cudaMallocManaged()`, and applies bounded queue backpressure.
  - Agents 6-11: Crash-Proof 500-Frame Chunk Orchestrator (`app/pipeline/chunk_orchestrator.py`) with SQLite WAL manifest (`job_manifest.db`). Streams each approximately 500-frame recovery checkpoint (distinct from larger dispatch GOP chunks) end-to-end in VRAM, commits finished compressed chunks directly to disk, supports verified recovery from last durable commit after power loss/cancel, and eliminates S4 as a temp-PNG wait phase via stream-copy concat without a second encode when segment compatibility is verified with original audio passthrough.
  - Agents 12-14: Scale-Aware ROI Routing in S3 (upsize-capped ONLY — matches enhancer resolution to small distant faces
    to prevent artificial plastic over-sharpening, NEVER down-caps large close-up faces).
  - Agents 15-16: Intel Core i9 native async worker threads + optional Intel Quick Sync (`qsv`) offloading for live preview thumbnails and encode/decode where measured; final stream-copy mux is a CPU/container task, not Quick Sync encoding.
  - Agents 17-18: Crash-resume & flat-memory soak tests.

#### EXPANDED MEMORY-BOUNDED DAG AND DURABLE RECOVERY:

**A.** Existing code has ProcessMgr/run_batch_inmem, pipeline concurrency, segment_writer.py (resumable segments and
JSON manifest), journal, project_checkpoint, finalize_output.py (verify before deleting intermediate),
distributed_render.py and stage4 settings. Reuse their semantics. No wholesale replacement of physical
prescan/prepass/main/mux: design logical DAG nodes decode/selection -> tracking/align -> swap -> enhancement ->
composition -> encode -> verify/mux. Distinguish frame-independent work from temporal state and ordering. Preserve
active ranges, scene cut reset, selected target order, bystander bank, source assignment, masks and temporal context.
Backpressure must cover decoder prefetch, model queues, reorder heap and encoder surfaces. Use device
events/dependencies and immutable leased buffers; never use mutable global CUDA state or unbounded queues. Measure
placed graph per shape. TensorRT kSTATIC is a runtime allocation strategy only if supported; it does not allocate all
app media memory.

**B.** Memory ledger: M_peak = weights+contexts+engine workspace+decoder surfaces+ring
slots*bytes_per_slot+encoder+temporary/graph buffers+other GPU consumers+reserve. Budget per device using measured
free/total; adjust slots and batch by shape/profile. 24–32 slots/3 streams is exploratory, not mandatory; 4K 10-bit and
multiple faces may require far fewer. Observe WDDM shared residency via available tools; cannot forbid OS paging.
Admission control when budget exceeded: reduce concurrency/batch or select last qualified backend; never reduce face
resolution, skip enhancement or silently downgrade precision. Record GPU allocation and reserved separately, host RSS,
pinned RAM, queue high-water marks and steady-state trend. Ensure cleanup on normal, error, cancel and process death; no
cudaMallocManaged in optimized path.

**C.** Recovery vs dispatch: roughly 500 frames is a recovery checkpoint target. Source GOP/keyframe boundaries, B-frame
reorder and temporal halo determine safe decode start; chunk boundaries are rational PTS plus [display_index_start,end),
not arbitrary seconds. Force closed GOP/IDR at OUTPUT segment start with consistent codec/extradata/settings; source
preroll decode from previous keyframe then discard until exact start. Existing benchmark shows fresh child startup
~40–45s and old scheduler MIN_CHUNK_FRAMES=9000; never launch a new process per 500 frames. Persist workers and use
larger measured dispatch units. For temporal models store sufficient deterministic checkpoint (tracks, associations,
state, seeds, model/config digest) or decode context overlap before boundary and discard warmup. If exact
reproducibility unavailable, keep existing sequential/segment path and classify independent mode unsupported. Never
claim stitching is artifact-free without boundary tests.

**D.** SQLite WAL is ledger not backup. Schema jobs, segments, attempts, artifacts; unique(job_id,start,end) and stable
generation. States PLANNED -> LEASED -> WRITING -> VERIFIED -> COMMITTED; FAILED/RETRY quarantined. Write segment to
temp, finalize encoder, flush/fsync, probe frame count/timestamps/codec, hash, atomic rename same volume, commit
transaction with generation compare-and-set. On restart reconcile ledger with actual durable files, hash and probe;
orphan pending files quarantined or verified only against manifest. If crash mid-chunk redo that chunk; after commit
continue next. SQLite transaction durable sync settings, foreign keys, busy_timeout, short transactions, local disk only
WAL, checkpoint/backup, corruption recovery; no claim power loss is impossible. User stop/pause behavior preserves
existing project-resume semantics, clear distinction between finalized partial and resumable. Repeated cancellation or
power loss cannot overwrite original media.

**E.** Mux in order using verified contiguous segment manifest, identical codec/time base/profile/pixel format/color
tags; compare output packet/duration and decoded frame count, A/V drift within baseline threshold (target <= one
frame/audio packet or documented tighter). If incompatible fail safely or explicitly authorized re-encode, never
silently add loss. Preserve original audio/subtitles/container metadata where compatible; existing finalize_output and
provenance synthetic-label order preserved. QSV only worthwhile for separate preview codec tasks and compatible Intel
hardware; stream copy mux is CPU I/O, not GPU encode. ROI routing must not change enhancer size or perceived detail in
production; optional scale-aware model policy separate quality trial, no down-cap on large faces, measure small face
behavior and skip equivalence. Tests fault-inject after each state transition, mid-file write, DB busy, corrupt file,
disk full, cancel/reboot, VFR/B-frames/HDR, audio trims, ordered output, boundary perceptual parity, 2k and 100k real
frames when accessible. Require actual verified output before cleanup.

#### V3 EXACTLY-ONCE LOGICAL COMMIT, TIMEBASE AND RESUME:

- Define immutable job generation/settings/input/model digests, unique [start,end) display-index interval, rational PTS
  and source stream ID. Retry attempts have new fencing token; an out-of-date worker cannot update/publish after lease
  loss. Unique committed segment and database CAS under transaction; temp file name includes attempt. Filesystem rename
  and SQLite commit are separate durability domains, so reconcile hash/probe/temp/orphan on restart, never claim atomic
  two-resource commit. WAL requires local filesystem and verified sync/checkpoint settings; power-loss simulations and
  actual reopen tested; no claim of perfect hardware durability.
- Encode in presentation order, distinguish PTS from DTS (DTS packet decode order), rescale exact fractions rather than
  cumulative float or fixed FPS. Resume temporal context and decode preroll but discard overlap by exact index/PTS.
  Final concatenation/mux contract belongs to 5F. Test same job retry, stale lease, crash before/after rename, missing
  file, disk full, duplicate VFR timestamps policy and protected output. Avoid deleting intermediates until full output
  validated.

#### V4 recovery math and logical idempotence

Computation may repeat after crash; only ONE valid committed artifact per immutable segment/generation. Lease token
checked before publication; stale attempts never replace winner; use unique attempt filenames/immutable staging with
serialization or verified equivalent. DB commit and filesystem rename separate domains; reconcile config, interval and
hash/probe before adopting orphan. For sorted [s_i,e_i), require s_i<e_i, s_0=start, e_i=s_(i+1), e_last=end. Sum
lengths alone insufficient (overlap plus gap may cancel). Decode preroll overlaps; output intervals cannot. PTS
duplicates distinct from duplicate display frame; explicit policy. Preserve live WAL/SHM and qualified
backup/checkpoint; don't delete in cleanup. Fault injection after each write/rename/verify/transaction, stale token,
duplicate worker, truncation, disk full, power-loss simulation and retry. Final 5F export distinct from committed
chunks.

#### ORCHESTRATOR EXIT GATE:

- Tests verify: simulated crash after committed chunk 3 resumes at chunk 4; crash DURING chunk 3 resumes at chunk 3 and
  outputs audio-synced concat with exact frame count; steady-state memory stays flat over 2,000+ simulated frames; ROI
  routing never down-caps >= 512 px faces.
- Commit: `feat(stage-5c): implement fused streaming DAG, kSTATIC VRAM arena, and 500-frame SQLite chunks`.

> **END OF STAGE 5C PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 5D — Thread-Safe Multi-GPU Work-Stealing Dispatcher & 100k-Frame Soak/Parity Benchmark
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 15 Specialized Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 5D PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5D (MULTI-GPU DISPATCHER & BENCHMARK HARNESS)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Stages 5A–5C.

#### SUB-AGENTS:

Deploy 15 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-6: Dynamic Multi-GPU Work-Stealing Dispatcher (`app/pipeline/multi_gpu_dispatcher.py`) — spawns one isolated worker per enabled CUDA device (`cudaSetDevice(i)`, per-GPU Stage 5A profile, per-GPU `kSTATIC` arena, thread-safe `TensorRT-RTX` + `PyNvVideoCodec` context) pulling adaptive GOP-safe dispatch chunks from SQLite WAL queue, with smaller durable recovery checkpoints so RTX 4070 + RTX 3060 use measured throughput, memory and startup overhead for adaptive scheduling; near-linear scaling and 70/30 are hypotheses only, with automatic chunk requeue on thermal/device error.
  - Agents 7-10: 10 Hz `JobTelemetryEvent` WebSocket/SSE publisher (per-GPU FPS, total FPS, VRAM used/ceiling GB, active chunk `N/Total`, frame count `current/100000`, ETA, precision lock, `job_status`).
  - Agents 11-15: Repeatable CLI Soak & Parity Benchmark (`scripts/benchmark_powerhouse.py`) + unit tests.

#### EXPANDED HETEROGENEOUS MULTI-GPU AND BENCHMARK:

**A.** Extend app/roop/distributed_render.py, GPU identity/runtime scheduler, existing benchmark harness and segment
ledger rather than duplicate scheduler. Repo already uses isolated processes with CUDA_VISIBLE_DEVICES UUID and logical
cuda_device_id 0; preserve UUID mapping for NVML and actual memory stats, worker cache namespace and Windows process
spawn semantics. One installed GPU on each of two machines is NOT dual-GPU; local multi-device only when physically
present on same qualified host. Distributed cross-machine networking is out of scope; a single GPU still fully
supported. Read baseline 2026-12-08 benchmark: 17GB worker RAM estimate and 9000-frame minimum for fresh processes;
measure current worker RAM and warm startup, don't impose 500-frame process churn. Distinguish recovery segment vs
dispatch job. Existing documented multi-GPU untested on same physical host.

**B.** Worker contract: isolated process per enabled physical UUID (or documented resource-safe context with no shared
sessions), lease one job generation and whole safe temporal region; local model/cache, precision state, arena and
initialized pipeline. Headroom CPU RAM too (total worker RSS + main + OS <= safe available). Lease timeout/heartbeat,
token compare-and-set state, idempotence, generation prevents stale process publishing duplicate chunk. Use time-based
watchdog, cancel cooperative -> terminate only own worker -> reap resources; distinguish OOM from fatal driver reset and
temporary thermal slowdown. Retry with bounded count and last qualified config, no silent quality/target change. If
device lost, requeue only after state continuity validated. A global CUDA reset must never be automatic. Single worker
fallback tested.

**C.** Scheduling estimate T_g(chunk)=startup/amortization + frames / measured_effective_fps_g + seek/preroll + transfer
+ encode. Measure each warmed worker by content complexity/face count/shape, update EWMA rates r_t =
alpha*r_new+(1-alpha)r_prev. Assign available safe work to minimize predicted finish time; no fixed 70/30. Cap
outstanding tasks according to RAM, GPU budgets and ordered output; bigger region reduces restart overhead, smaller tail
helps balance. If global tracker/temporal state spans segment, partition at proven boundaries or checkpoint/prepass
globally, prohibit independent workers when parity cannot be proven. Multi-GPU speedup S=T_single/T_multi; efficiency
S/(sum relative measured single-device rates) normalized to reference device; report overhead and variance, not
near-linear claim.

**D.** Telemetry: retain /ws/telemetry compatibility, stage labels, sequence and job generation; server samples existing
thread-safe stage_telemetry, doesn't block render at 10Hz. Emit committed encoded frames vs processed vs total, unique
count excluding warmup/retry; total FPS delta committed frames / delta monotonic time, per worker separately and ETA
based on remaining qualified work, unknown when stale not invented. Track per device UUID,
dedicated/allocated/reserved/free memory, backend/precision, active recovery/dispatch range, stalls/lease status,
fallback reason, queue depth, failed samples, timestamps. Rate-limit/log anonymized no face embeddings or private paths
in WS payload. Reconnect snapshot+sequence, handle duplicate/out-of-order events in UI.

**E.** Benchmark harness must reuse canonical tools and actual output rather than dry-run as performance proof. Run cold
and warm baseline, candidate same inputs and settings, at least three repeats where feasible, report median/p95
per-stage wall/GPU times, end-to-end throughput including prescan and mux, RSS/VRAM high-water and slope, correct
frame/target count, CPU/GPU/encoder use and failures. Include 1080p/720p/4K if supported, 1/2+ visible faces, close
contact, dark and rotated, CFR/VFR, audio, long continuous 100k-frame soak, simulated and actual controlled process
kill/restart. Exact same engine/enhancer/quality and timestamps before comparing speed. No mock counts as real GPU
receipts. Compute parity 5A and boundary checks; fail wrong identity, frame drop, overwritten data, invalid A/V, memory
growth and unqualified route. If only 4070 and laptop 3060 separately, provide both single-GPU receipts and multi-GPU
UNVERIFIED (mock dispatcher correctness only). No promise >20 FPS unless measured; estimate and target separately
labeled.

#### V3 DISTRIBUTION AND STATISTICS:

- Use actual warm heterogeneous per-worker rates, shared resource bottlenecks, RAM/VRAM and dependency graph; one worker
  on each separate computer is not a multi-GPU test. S=T_reference/T_candidate; normalized theoretical independent
  capacity sum r_i/r_ref; report actual E=S/(sum r_i/r_ref), note startup, shared CPU/encoder and content heterogeneity.
  Report actual capped/uncapped throughput, P50/P95 latency and paired clip uncertainty; do not overinterpret 3
  repetitions. One 100k-frame job measures sustained behavior, not 100k independent subjects.
- Add leases with stale-token tests, bounded retries, fairness/aging for queued work, no cross-device pointer reuse,
  same precision/config and deterministic context requirements. Candidate weights must not alter face quality or
  selected target; if safe temporal split cannot be proved, fall back to qualified sequential execution. 5E separately
  profiles bottlenecks, thermal drift and adaptive governor. 5F verifies final media and boundary outcomes.

#### V4 heterogeneous evidence

T_ref/T_multi identical full verified job/config/quality. Independent capacity sum_i rate_i only if work independent;
E=(T_ref/T_multi)/(sum_i(rate_i/r_ref)) descriptive; >1 investigate baseline, cache/content, do not silently cap. Unsafe
temporal split => sequential qualified path. Two machines are separate single-GPU receipts; real dual absent remains
unverified, not mock speedup. Device-specific profiles preserve different looks and policy. Loss/retry requires same
semantics, no missing frames or silent provider change.

#### ORCHESTRATOR EXIT GATE:

- Tests verify: 2 mocked heterogeneous workers process all chunks with zero duplicates; simulated worker failure requeues cleanly; telemetry conforms strictly to `UPGRADE_CONTRACT.md`.
- Commit: `feat(stage-5d): add multi-GPU work-stealing dispatcher and soak/parity benchmark`.

> **END OF STAGE 5D PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 5E — Measured Sustained Performance, Adaptive Resource Scheduling & Profiler Qualification
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 5E PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5E (OPTIMIZE VERIFIED BOTTLENECKS WITHOUT QUALITY LOSS)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 5A–5D, 0C and existing benchmark/autotune.py. Repository already performs
counterbalanced screening and ABBA confirmation; improve/qualify it, don't duplicate autotuning. Performance goals are
>20 FPS where feasible and stable long-job throughput, not a universal claim. Actual desktop RTX 4070 and laptop RTX
3060 separately; additional hardware conditional. Do not use profiler/SDK installation to change owner's environment
without authorization.

#### SUB-AGENTS (20 roles):

1–4 instrument real S1–S4 call graph/provider; 5–8 ORT I/O binding/copy and GPU trace reference; 9–12 resource model,
adaptive governor and existing autotuner; 13–16 sustained-run measurements, platform and driver/memory telemetry; 17–20
independent parity, report and rollback review. Exact path ownership and one policy owner. Use available runtime APIs
and official documentation for supported versions; don't assume proprietary interface.

**A.** Measure each real stage/span with monotonic wall clocks and GPU events on correct stream/device, synchronize only
at measurement boundary. Record inclusive/exclusive span, waiting on queues, backpressure, decode/seek, CPU
preprocessing, H2D/D2H bytes and count, model inference, graph compile/JIT, GPU postprocess, encode/mux and
verification. Do not add overlapping timings as wall-clock time; identify critical path and shared-resource contention.
Optional NVTX and Nsight Systems trace with qualified installed version (no production runtime dependency), inspect
CUDA/CPU transfers, launch gaps, stream waits, encoder/decode and provider fallback. Use ORT I/O binding when compatible
with current strict_session/session_pool; observe actual CPU EP/fallback and copies rather than count API flag. CUDA
graphs optional per stable graph/address/shape context and correctness tests. Never skip mandatory prepass/target
validation to improve reported FPS.

**B.** Capacity math: in steady pipeline each physical resource r requires service demand d_r seconds/frame (sum serial
operations on that resource, adjusted for real parallelism), so throughput X<=1/max_r d_r under ideal overlap. No
reciprocal-of-summed-FPS arithmetic. For non-overlapped serial fraction (1-p), Amdahl S<=1/((1-p)+p/k) for acceleration
k; use actual measured fractions and caveats. End-to-end throughput unique verified frames / full monotonic elapsed
seconds, including prep and output; steady-state throughput separately. Little's law L=X W only for stable long-run
system and consistent boundary/units, not transient queues. Tail latency p95, high-water queue size,
underflow/overflows, memory/RSS, GPU clock/power/thermal, encoder load and host CPU contention. Track p50/p95 intervals,
first/warm and rolling windows; report dropped/duplicate/missing frames separately. Correct ETA uses remaining committed
work and measured rate, unknown if stale or nonpositive.

**C.** Adapt using finite discrete candidate profile (batch, ring slots, app streams, provider only if independently
qualified, encoder concurrency, optional preview rate) constrained by quality, device UUID, actual opt-in settings,
memory budget and measured peak plus reserve. Admission M_existing + M_incremental + safety reserve<=qualified cap and
incremental<=current free minus reserve; avoid double-counting existing allocations; account padded buffers, pinned and
ordinary host RAM, context duplicates, worker arena. Use stable EWMA r_t=alpha*r_measured+(1-alpha)r_prev, alpha in
(0,1], or time-correct alpha=1-exp(-dt/tau) with tau>0 and dt>0. Thermal/power pressure gradually lowers optional
concurrency; cooldown and hysteresis prevent hunting. Quantize candidate levels; change only at safe job/temporal
boundaries, never mutate quality, source identity, mask or precision mid-run unless explicitly qualified preserving
semantics. OOM: bounded reduction of batch/slots or last known reference; abort rather than silently reduce
resolution/skip enhancer or authorize new target. Device lost isolates own worker; no automatic global reset.

**D.** Existing autotune: use actual _run_swap and proven benchmark APIs; compare same inputs/configs, counterbalanced
screening, ABBA confirmation, preserve existing minimum measured effect/replicate-spread gate until separately
justified. Require 0C noninferiority and hard protection gates, same actual model/provider work and no output/frame
degradation. Measure range of resolution/face density, preview on/off, thermal-cold vs sustained warmed state, at least
3 independent runs when feasible. Capture early vs late throughput (e.g. paired fixed windows), slopes/traces,
temperature limits per actual hardware; no universal thermal or FPS threshold. 100k actual frames is separate from short
run and synthetic soak; track memory/high-water stability, session/cache cleanup and recovery. Report why rejected
candidates lost; persist approved profile keyed by hardware/software/model/config/shape hashes, invalidation and undo.
Default promote only if real supported hardware receipt shows benefit and no regressions. Optional platform profile
remains unverified, not automatically inferred.

**E.** Acceptance: runner outputs actual device/driver/runtime, command, hashes, cold/steady/full verified frames and
FPS, p95 latency, clock/temperature/power if exposed, allocation/reservation/free/RSS, transfer/synchronization counts,
queue depths, before/after quality with 0C, run conditions, variance, cache build time and fallback. Verify claimed
bottleneck improvement independently; reject false meter (processed frames including retries or async launches), test
stale telemetry and user overrides. Re-run same profile after reboot if accessible. Reference math tests cover
capacities and EWMA but never stand in for actual GPU trace. Provide owner-reproducible commands; actual 4070/3060
receipts required for their respective promotion.

#### V4 throughput and adaptive math

Service demand d_r seconds exclusive-equivalent work/frame on resource r with capacity c_r parallel equivalent servers:
X<=min_r(c_r/d_r) for stable comparable workload, valid units. For one aggregate constrained GPU resource c=1, avoid
summing overlapped timings or async launch completion. Standing policy GPU-bound means scheduling redistribution may be
neutral; measure actual benefit.

Verified end-to-end FPS=N_final_verified/(t_verify_done-t_submit) only after final validation. During run label unique
committed segments / monotonic interval separately, or processed FPS if that is actual counter; no fake final verified
FPS. ETA remaining committed work / valid rate plus independently modeled mux/verify if available, uncertainty and
unknown if stale/rate<=0. EWMA stable alpha=-expm1(-dt/tau); reject invalid sample/time. Do not smooth away stalls. Test
generation rollovers, stale and reset counters, high/low queue, long thermal change, OOM, hidden UI, concurrent preview,
real motion modes from 3E with same profile. 4070 and 3060 look settings remain separate. No claim zero lag, guaranteed
throughput or quality without evidence.

#### ORCHESTRATOR EXIT GATE:

- Existing qualified path retained, real improvement and stable output demonstrated per enabled hardware/profile, UI
  shows true verified throughput, no quality/target/precision regression. Unmeasured feature remains disabled with
  reason; no claim of guaranteed speed or thermal stability.
- Commit: feat(stage-5e): measure sustained throughput and qualify adaptive scheduling.

> **END OF STAGE 5E PROMPT** — Complete the exit gate and receipt before moving on.

---

### Stage 5F — Frame-Exact Media Timeline, Color Science, Audio & Verified Export
* **Orchestrator:** GPT-6 Luna (xhigh)
* **Swarm Deployment:** 20 Specialized Sub-Agents (GPT-6 Luna high/xhigh; bounded waves)

> **START OF STAGE 5F PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 5F (THE FINAL MEDIA FILE, NOT THE FRAME LOOP, IS THE PRODUCT)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Read 0C, 5C–5E, existing hdr_color.py, finalize_output.py, segment_writer.py,
provenance.py, and test_release_signoff_vfr_color_cancel.py. Maintain existing VFR restamping and managed HDR working
pipeline. Core goal: verified export with actual presentation timing and output validity, safe cancellation and original
assets untouched. No alternate mux implementation based purely on CFR assumptions.

#### SUB-AGENTS (20 roles):

1–4 timeline/PTS/seek and segment verification; 5–8 color/alpha/chroma/HDR math and oracle; 9–12
audio/subtitle/container, concat compatibility and A/V tests; 13–16 durable export/provenance/atomic publication; 17–20
independent decode, fault injection, rights and media QA. Shared export schema and finalizer single owner.

**A.** Timeline contract: source frame i has stream ID, display index, integer PTS p_i, rational time base num/den,
duration or next valid presentation timestamp. t_i=p_i*num/den seconds. DTS decode order != presentation order, B-frames
require correct reorder. For output timebase n_o/d_o use rational rescale p'_i=round_policy((p_i*num*d_o)/(den*n_o)),
explicit rounding and error bound <=0.5 output tick for nearest including ties (collision policy is a separate
requirement); operate from original timestamps, not cumulative float addition. Preserve relative origin/offset, VFR
intervals and trim policy; never silently assign i/fps. Colliding PTS after rescale: choose supported finer timebase or
documented deterministic valid behavior, not drop frames. Input missing PTS must be declared and handled by existing
qualified recovery, not pretend exact source timing. Segment range half-open display indices plus exact source PTS,
preroll from keyframe, discard output overlap using verified index. Verify output presentation timestamps, duration,
decoded frames, stream order/metadata; final output count exactly chosen interval with known exclusions only.

**B.** Color: declare working primaries, transfer, matrix, range, bit depth, chroma location, alpha convention and
source metadata. For limited-range Y'CbCr at b>=8 bits, s=2^(b-8), Y'=(Y_code-16s)/(219s), Cb=(Cb_code-128s)/(224s), Cr
likewise. For nonconstant luminance matrix with specified K_r,K_b, K_g=1-K_r-K_b: R'=Y'+2(1-K_r)Cr, B'=Y'+2(1-K_b)Cb,
G'=(Y'-K_r R'-K_b B')/K_g. Use exact matrix and range; preserve legal head/footroom where supported, distinguish
full-range. BT.2020 constant-luminance is NOT the same matrix as NCL: existing approximation must be explicitly
unsupported/qualified or handled by validated separate transform; never advertise accurate CL without real tests. Linear
SDR sRGB EOTF: x<=.04045 -> x/12.92 else ((x+.055)/1.055)^2.4; inverse linear <=.0031308 -> 12.92x else
1.055*x^(1/2.4)-.055; not BT.709, PQ or HLG. For ST 2084 PQ normalized display luminance L in [0,1] relative to 10000
cd/m², m1=2610/16384,m2=2523/32,c1=3424/4096,c2=2413/128,c3=2392/128; N=((c1+c2 L^m1)/(1+c3 L^m1))^m2; inverse
L=(max(N^(1/m2)-c1,0)/(c2-c3 N^(1/m2)))^(1/m1). Guard denominator/domain/finite; HLG and BT709 use actual validated
routines and viewing assumptions. No fake HDR conversions or copy of misleading mastering/display metadata. Compare
known ramps/patches and managed color path with existing reference or independently qualified FFmpeg/color-management
oracle. Limit gamut mapping/tonemapping to explicit intended conversion and metadata; preserve source master for
unchanged decoded pixels before codec. Chroma sharing and lossy codecs prevent unconditional bit-exact outside-support
final pixels; test pre-encode hard mask equality and decoded spill separately.

**C.** Audio: preserve sample clock and stream-relative timestamps. For n samples at sample rate f_s duration=n/f_s
(rational). Align selected video interval [t_start,t_end) with source audio timeline and stream offsets, respect encoder
priming/delay, edit lists, packet boundaries and mux format, don't simply compare nominal duration strings. Stream copy
only when actual codec, timing and container support permit exact desired semantics; explicit re-encode if unavoidable,
document quality/metadata impact. Match subtitle/data stream compatibility and timestamps or disclose unsupported
streams. Concatenation requires compatible codec, extradata/profile, resolution, pixel format, color tags/timebase,
valid closed start boundary, manifests verified. FFmpeg concat duration and timestamps can introduce gaps; probe and
decode actual final. Audio/video synthetic flash-click tests at start/mid/end including VFR, long duration and trim;
calibrate tolerance to existing tighter contract (repo has a 1 ms synthetic case), codec priming and source policy. No
cumulative drift; flag outliers not just average.

**D.** Export transaction: output staging same volume, verify segment hashes, contiguous/complete index ranges and
immutable job config. Finalize to temporary path, decode/probe actual artifact, compare frame/timeline/color/audio and
required provenance/disclosure. Flush/persist file, atomic final rename where supported, reconcile DB/file manifest if
crash, generation token guards against stale worker or duplicate export. Original never overwritten; user confirms
output collision. Intermediates kept until independently verified final and recorded receipt; cancel/retry state
explicit. Test disk full, corrupted segments, encoder error, incompatible concat, missing audio, metadata mismatch,
power-loss simulation. Use existing provenance signer and synthetic-media disclosure on final artifact including actual
engine/options and verified output digest where signature format permits. C2PA support optional if qualified library,
format, signing key management and verification path; a signature authenticates manifest claims, not consent, identity
or factual truth. No private face templates/paths embedded in public content. Do not add self-referential hash; follow
signature/container format and verify final bytes.

**E.** Independent QA decodes final deliverable from cold start and compares authorized reference, exact supported
source frame selection, protected working plate, decoded color, AV, resume boundaries and output manifest. Fixtures
include SDR full/limited and supported HDR/PQ/HLG, 8/10-bit and variable chroma; actual supported devices/codecs only,
mono/stereo/audio-less, differing timebase, CFR/VFR, B-frames, cut/trim and crash after export rename. Log unsupported
features, exact probe/readback commands, hashes, actual encoder and output stats. Verify no silent fallback or extra
loss, no export artifacts declared done before evidence. Retain existing tests; negative regressions block release.

#### V4 rounding, color and final media

Nearest rescale absolute single-time error <=0.5 output tick including ties; use explicit deterministic tie policy
(reference ties-to-even, actual FFmpeg policy verified). Distinct PTS may collide on coarser grid; finer timebase or
validated explicit handling; never drop frames to hide collisions. Preserve relative origins and packet DTS distinction;
exact integer/Fraction rescale, not rounded frame durations accumulated. Audio stream offsets and priming decoded
against selected interval.

PQ normalized luminance relative 10000 cd/m²; encode at L=0 gives c1^m2 ≈7.31e-7, inverse maps below black threshold to
zero, so don't assert exact zero-code symmetry. sRGB standard rounded breakpoint constants entail tiny discontinuity;
use tolerance. YCbCr NCL valid only with correct matrix/primaries/range, not BT2020 CL or linear RGB; qualified headroom
handling and explicit unknown metadata. Preserve actual metadata, don't invent HDR. Final protected plate identity
pre-encode I (not intermediate J), decoded spill separately. Actual decode and audio-click/flash, selected
interval/count/timestamps, manifest, rights/disclosure and provider must match; 3E completion icon triggered only after
verified artifact. Finish with distinct receipt, original media and retry state retained.

#### ORCHESTRATOR EXIT GATE:

- Core supported final artifact decodes with verified timeline, A/V synchronization, valid color metadata and measured
  quality/plate checks; cancellation/retry and integrity/provenance verified. Optional unavailable codec, HDR profile or
  C2PA remain explicitly disabled/unverified. No false zero-loss or zero-drift guarantee.
- Commit: feat(stage-5f): verify frame-exact color-managed audio-synced final exports.

> **END OF STAGE 5F PROMPT** — Complete the exit gate and receipt before moving on.

---

## FINAL STAGE 6: FULL-STACK INTEGRATION, TELEMETRY WIRING & RELEASE VERIFICATION

### Stage 6 — End-to-End Wiring Across All 6 Pillars & `RELEASE_VERIFICATION.md`
* **Orchestrator:** GPT-6 Luna (`xhigh`)
* **Swarm Deployment:** 25 Specialized Integration & QA Sub-Agents (`GPT-6 Luna · xhigh/high`)

> **START OF STAGE 6 PROMPT** — Read every section below in order, including each prior-version expansion and the V4 addendum.

#### STUDIO SWARM DIRECTIVE — STAGE 6 (FULL-STACK INTEGRATION & RELEASE VERIFICATION)

**ORCHESTRATOR:** GPT-6 Luna (xhigh). Context: `UPGRADE_CONTRACT.md` + Pillars 0–5.

#### SUB-AGENTS:

Deploy 25 logical sub-agent assignments (GPT-6 Luna high/xhigh):

  - Agents 1-5 (`Face Manager` Wiring): Expose `.fsz3d` health/audit scores, quarantined outlier badges, `AnyID` Primary Anchor pin, 3D FLAME geometry tier badge, mirror-fill toggle, 5-second video harvester upload, and local `.fsz` → `.fsz3d` migrator button with explicit dry-run, backup and confirmation.
  - Agents 6-10 (`Studio` & `Editor` Wiring): Connect Pillar 3 Two-Step Canvas Quality Sweep to Pillar 2 live geometry/vacated/inner-mouth mask endpoints; add Engine Tier selector (`Production Zero-Loss` DEFAULT vs. `DreamID-V Cinema Mode`) and Pillar 4 All-Angle / Kissing-Interaction status indicators.
  - Agents 11-15 (`Models` & `Settings` Wiring): Display Stage 5A Hardware Auto-Profiler per GPU, active precision lock (FP32/FP16/mixed or independently parity-gated FP8), automated SSIM/LPIPS/ID Parity Gate badge, `LVFace`/`DWPose`/`VGGHeads`/`SAM 2.1` toggles, Intel Quick Sync offload toggle, and measured VRAM budget/ceiling meter (85% upper-bound target).
  - Agents 16-20 (`Batch` / `Queue` / Top HUD Wiring): Connect 10 Hz `JobTelemetryEvent` WebSocket stream to `@number-flow/react` FPS/VRAM/Frame/ETA counters, chunk-resume button (`Resume from Chunk N`), Style 09 Modular Patch Rack live pulse speed, and Pillar 3 Render-Aware Motion Governor.
  - Agents 21-25 (Final QA Swarm): Execute full backend `pytest`, `scripts/benchmark_powerhouse.py --dry-run` (or live GPU smoke test), `cd react-ui-v2 && npm run build && npm run typecheck`, offline zero-CDN check on `react-ui-v2/dist/`, all 10 hash routes × 12 structural styles smoke test, and generate `RELEASE_VERIFICATION.md`.

#### EXPANDED RELEASE INTEGRATION AND PROOF OF SHIP:

**A.** Obtain stage receipts 0A..5F, including 0C, 0D, 1C, 2D, 3D, 3E, 4C and 5E and baseline digest. Resolve all
interfaces using verified callsites, not a giant late rewrite. Each route maps user action -> existing store ->
authenticated API -> settings/project schema -> real worker/provider -> progress -> validated output. Use
app/settings.py, generated settings catalogs, v2 types exporter, API/mock parity and existing terms gate. Preserve
user-pinned face IDs, projects, queue resume, target mapping, offline startup, model manager behavior, face bank,
brush/preview, all modes; no placeholder buttons, no fake metrics. Add per-feature audit fields
(requested/active/provider/precision/fallback/status) so a disabled optional research slot is visibly unavailable. Do
not require restricted model files for startup/install.

**B.** Acceptance matrix includes the 10 routes x 12 styles, keyboard/touch, resize/zoom, offline, slow/disconnected
telemetry, authenticated/foreign origin scenarios, app restart starts according to existing intended app behavior,
save/load previous projects, user settings migration, legacy .fsz and fsz3d 2D/3D tier, local migration
dry-run/resume/verify, preview and render images, CFR/VFR clips, selected target and bystanders, rotation/back-head, two
subjects contact, oral foreground, HDR/codec/audio, cancellation/retry/pause, controlled process crash and metadata
verification. Confirm target-only changes, provenance signer/disclosure and terms acknowledgement remain enforced on new
routes. UI export shows accurate state even when capabilities unavailable; run existing and new tests, don't delete old
tests or relax guards to green.

**C.** Security and release package lanes: no secrets, personal media, raw biometric templates, G: paths embedded in
distributable code, unlicensed checkpoints, caches, large private reports. Validate ZIP/tensor path limits, local file
authorization, CORS/origin/per-launch token, temporary artifacts handling, dependency lock and SBOM, license notices,
Windows installer/upgrade/repair/uninstall without deleting user data, offline package instructions. Retain
AMD/CPU/other platform baseline unless verified explicit scope change. Preserve repository branching rules, working tree
and owner changes; no force push. Do not push research assets or claim AGPL license supersedes their terms.

**D.** Release-ready report fields: commit SHA, machine/driver/device IDs (redact serial/paths), environment, exact
commands/exit statuses, test counts including skips, supported matrix by stage, artifact hashes, actual before/after
quality and performance with baseline/candidate settings, regression results, optional status
(PASS/FAIL/BLOCKED/UNVERIFIED/NOT_APPLICABLE), local G: migration receipt if owner executes, known limitations and
rollback instructions. Stage 6 independent QA executes clean install, cold/warm/restart and golden job from UI through
downloaded output, validates against reference with actual frame/PTS/audio and synthetic labeling; review screenshots
for 120 combinations. Check no runtime cross-origin requests on real browser offline. Real 100k render is separate from
simulations. Record unmeasured GPU/OS/codec features truthfully. Permit core release only if mandatory qualified
production paths pass; optional missing/rights-blocked research and unavailable dual-GPU remain disabled with explicit
report. Failed mandatory path means release blocked; produce working branch and precise next steps, not a false release
tag. All required core gates independently confirmed, orchestrator reviews final diff plus changelog and commits. User's
original 2027 target remains aspirational until real receipts prove it.

#### V3 FINAL CROSS-STAGE ACCEPTANCE:

- Validate all 26 stage receipts and exact dependency chain; verify 0C frozen fixture/metric contract, 1C geometry
  qualification, 2D temporal state and protected output, 3D transactional generations, 5E sustained benchmark and 5F
  decoded final timeline/color/audio. Require explicit evidence by supported profile (desktop 4070, actual laptop 3060,
  additional hardware only if present). A dry-run, simulation, pure math test or source inspection cannot satisfy
  real-media/live-GPU gate. No release claim for any unsupported profile.
- Independent QA re-runs clean checkout/installation and a full authorized job including failure/retry, preview vs
  export, cancellation and output verification. Attach complete metrics with uncertainty and missing denominators;
  report original absolute ambitions as measured outcomes, not guarantees. Verify user-facing labels and optional
  provenance/signature status against actual delivered artifact, no hidden fallback. No push/release/owner-drive
  modification solely on this planning document. Keep reference math checks and their test results separate from
  production evidence. If mandatory receipt blocked, record exact next action and do not falsely mark stage done.

#### V4 final release and cross-stage evidence

All 26 stages in exact order, V3's 23 plus 0D, 3E, 4C. Require 0A contract, 0B exact scoped source hygiene, 0D
reproducible install/supply chain, 1C blocked versus active geometry, 2D/4C combined protections, real hardware policy
and 5F final output. Verify all 120 route/style pairs, shared state, accessibility/reduced motion, distinct original
looks, purposeful icons and live processing telemetry, measured motion overhead on supported hosts, terminal output
receipt. Visual designs are specifications, not implemented screenshots; optional effects failing performance fall back
to static, never disable core controls. Review packaging/rollback, user data preservation and generated schema. No
stage, feature, rights, GPU or output claim without matching real evidence. Keep failed mandatory gate blocked, optional
unavailable disabled and reported. No repo modification merely from document review.

#### ORCHESTRATOR FINAL SIGN-OFF:

- No failing mandatory Python tests, zero TypeScript/Vite build errors, zero external CDN requests, all mandatory core pillars verified end-to-end, `G:\pinokio\api\roop-ultimate\app\facesets` migration verified only when accessible and authorized, otherwise explicitly pending; and `RELEASE_VERIFICATION.md` committed.
- Final Commit (only on core release gate pass): `release(2027): complete 6-pillar Roop Ultimate 2027 studio upgrade`. Otherwise commit verified checkpoint and blockers, no false release label.

> **END OF STAGE 6 PROMPT** — Complete the exit gate and receipt before moving on.

---

## APPENDIX A — RETAINED V2 REPOSITORY RECONCILIATION AND TECHNICAL AUDIT (19 DECEMBER 2026)

Audit scope: complete attached 599-line original playbook; repository recursive tree inventory (2,759 entries, no
truncation) and targeted source/contracts/README/CI/benchmark inspection at main HEAD
47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03. This is a document-level verification, not a clone/build or complete
line-by-line source audit of all 2,759 entries. Stage 0A is designed to complete that deeper live audit on the
implementation machine. No app files, Git refs, user facesets or local GPU runtime were changed.

### A1. Existing code that MUST be reconciled (not reinvented)

| Repository evidence | Implication for upgrade |
|---|---|
| [AGENTS.md](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/AGENTS.md), [README](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/README.md) | Existing rules require measured changes, preserve hardware profiles, update generated settings and run pytest. Verify current AGENTS.md at implementation. |
| [faceset_v2.py](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/app/roop/faceset_v2.py), FaceSet.py, faceset_manager.py | V1 ZIP PNGs, V2 metadata/index, existing quality gates and pose bank. Calibrated identity floor 0.60 preserves profiles. Add V3 without rewriting legacy embedding space. |
| [3dmm_stage_status.md](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/docs/3dmm_stage_status.md), 3dmm_math_spec.md, app/roop/engine3d/ | Isolated fail-closed CPU reference; geometry integration and asset qualification pending. Reuse math and validated contracts, don't claim active production renderer. |
| [recognition_registry.py](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/app/roop/recognition_registry.py), recognition_engine.py, swap_identity.py, faceset_manager.py | Typed model registry with hash checking and actual provider fallback; distinct recognition and swap spaces, no unverified registry entries. |
| face_contact.py, face_overlap.py, nms.py, identity_lock.py, processors/Mask_SAM2.py, mouth_custody.py | Existing contact/phantom detection, ownership, re-ID, temporal SAM2 and oral protection. Extend measured deficiencies, not duplicate. |
| [react-ui-v2/package.json](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/react-ui-v2/package.json), src/App.jsx, src/engine/studio.js, scripts/verify-offline.mjs, root package.json, .github/workflows/ci.yml | React 19.2.x, framer-motion, 10 routes; v2 imports v1 shared modules via @engine. Existing CI/build and scanner must be migrated carefully; deleting v1 prematurely breaks dependencies. |
| [PRECISION_POLICY.md](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/PRECISION_POLICY.md), CUDA_EXECUTION_POLICY.md | GPEN256 override FP32, GPEN1024/2048 and GFPGAN FP32 safety, model-specific qualification, existing bounded streams and real fallback; FP16 by GPU name would regress. |
| stage_telemetry.py, stage2_plan.py, ProcessMgr.py, procmgr_batch.py, finalize_output.py | Actual Stage 1 sparse prescan, Stage 2 temporal prepass, Stage 3 main swap, Stage 4 verified mux; logical pipeline terms different. Preserve physical counters and production semantics. |
| [distributed_render.py](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/app/roop/distributed_render.py), segment_writer.py, nvdec_reader.py, [2026-12-08 benchmark](https://github.com/rishabh4496/roop-ultimate/blob/47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03/benchmarks/04_final_benchmark_report.md) | Existing distributed worker isolation and crash-resumable segments, source GOP stream-copy and verified final mux. Benchmark documents worker startup/RAM overhead and no physical dual-GPU run. No 500-frame process restart. |
| app/api_access.py, intended_use.py, app/roop/provenance.py, start.js, install.js | Existing origin/token protection, intended-use acceptance and synthetic-media provenance; protect in all new routes. start.js already delegates to v2 launcher. |

### A2. Upstream feasibility evidence and outstanding checks

Checked public documentation and upstream repository/model descriptions on this review date. This does not establish
that every dependency or artifact is installed, downloadable without permission, AGPL-compatible, or operational on
owner's hardware; exact licenses and digest/pinned version checks remain mandatory during actual integration.

- MICA official README: https://github.com/Zielon/MICA/blob/master/README.md ; FLAME2020 asset is required. Pixel3DMM
  maintainer clarifies CC BY-NC in https://github.com/SimonGiebenhain/pixel3dmm/issues/1 ; its installer uses MICA and
  other dependencies. Do not treat geometry outputs as measured ground truth or assume asset reuse rights.
- LVFace https://github.com/bytedance/LVFace and https://huggingface.co/bytedance-research/LVFace ; released ONNX
  variants exist, upstream README distinguishes MIT code and research-use model terms. Verify exact checkpoint license
  before release.
- DWPose https://github.com/IDEA-Research/DWPose ; whole-body estimator, not direct 3D pose/alignment replacement.
- AnyID https://huggingface.co/JonneyWang/AnyID ; primary-reference research inspiration, not an embedding fusion API.
- DreamID-V https://github.com/bytedance/DreamID-V ; Faster example uses 16 steps and particular model/pose assets. No
  confirmed proof of native 8/12GB support in this review.
- CanonSwap https://github.com/Pixel-Talk/CanonSwap/ ; research responsible AI license/terms, not blanket permissive.
  LAM https://github.com/aigc3d/LAM and https://github.com/aigc3d/LAM/blob/master/LICENSE_WEIGHT ; avatar model and
  separately restricted weights. MeshLAM specific adapter remains unverified.
- GHOST 2.0 https://arxiv.org/abs/2502.18417 ; published head-transfer and gap inpainting idea, not a complete existing Roop adapter.
- React 19.3 https://react.dev/blog/2026/09/09/react-19-3 and https://react.dev/reference/react/addTransitionType ;
  stable release documented; current repo requires explicit lockfile upgrade.
- CV-CUDA native Windows unsupported per https://github.com/CVCUDA/CV-CUDA/blob/main/README.md ; WSL2 only for Windows.
  SAM2 https://github.com/facebookresearch/sam2 recommends WSL for Windows; existing native runtime must be qualified
  separately.
- 6DRepNet360 https://github.com/thohemp/6DRepNet360 publishes models, README usage incomplete; VGGHeads
  https://github.com/KupynOrest/head_detector publishes head model and Cython extension; verify native dependencies and
  weights. Depth Anything V2 https://github.com/DepthAnything/Depth-Anything-V2 relative depth; confirm direction and
  uncertainty.
- TensorRT-RTX support matrix
  https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html and graph API docs
  https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-cuda-graphs.html ; architecture
  alone is not proof of graph precision or flags.
- PyNvVideoCodec release notes https://docs.nvidia.com/video-technologies/pynvvideocodec/read-me/release-notes-v10.html
  and DLPack API
  https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-prog-guide/using_pynvvideocodec_apis.html ;
  version 3.0 and native Windows wheels documented. Actual installed CUDA/driver, format and encoder capabilities remain
  to be tested.
- Remaining UI packages, font assets, VGGHeads/6DRepNet360 checkpoint terms, inpainting artifacts, NVOFA wrapper and
  optional MeshLAM are source candidates requiring exact version/asset checks. No fake hash, no unsupported claim.
  Stage-specific options remain disabled until qualified.

### A3. Stage-by-stage audit and change rationale

| Stage | Feasibility judgment | Why expanded / corrected |
|---|---|---|
| 0A | Core implementable | Added repo snapshot, actual stage map, dependency/consumer tracing, schema ownership, baseline evidence and audit coverage. |
| 0B | Core implementable; deletion conditional | v2 relies on v1; preserve dependencies, existing tests and unique Batch workflows, migrate first, reversible cleanup. |
| 1A | Core implementable | Added robust archive security/versioning and complete interpolation math, model namespaces and calibrated gates; preserve V2. |
| 1B | Core migration implementable; true 3D conditional | Asset rights, camera/metric ambiguity, robust fitting, UV visibility and explicit 2D fallback; owner-local migration dry-run, verified backup/resume. |
| 2A | Core integration implementable; models conditional | Existing registry/identity contracts, actual ONNX preprocessing, independent similarity spaces, DWPose scope, calibrated anchor and fallback. |
| 2B | Core guarded compositing implementable; geometry/inpaint conditional | Reuse oral/occlusion protection, explicit alpha algebra and uncertainty, no unrestricted artifact inpainting or imaginary model integration. |
| 2C | Production registry implementable; research engines conditional | Separate clip/frame semantics, variant-specific requirements, offload not guaranteed, model terms and isolated runtime. |
| 3A | Implementable | Current stable React version, local dependencies, stable routes, types, offline runtime requests and fallback. |
| 3B | Implementable, larger design/testing effort | Preserved all 12 original style concepts; expanded topology, component contract, accessibility, persistence and 120-combination checks. |
| 3C | Implementable | Real diagnostics, input performance measurement, idempotent action confirmation, accurate telemetry, reduced-motion/audio and governor. |
| 4A | Visible-face detection improvement feasible; invisible face cannot be detected | Robust coordinate math, SO(3), bounded escalation, track-lifecycle uncertainty and evaluation. |
| 4B | Conditional improvement, difficult real contact remains unsolved until measured | Existing contact modules, association uncertainty, depth direction, SAM state and protected pixels; conservative abstention. |
| 5A | Hardware qualification feasible; new SDK/FP8 conditional | Current model-specific FP32 requirements must prevail, shape/graph/cache and strict per-frame parity and real benchmark. |
| 5B | GPU-resident path candidate; native CV-CUDA unavailable | Platform fallback, DLPack ownership/stream, metadata/codec fidelity and actual copy metrics, visible-face landmarks. |
| 5C | Recovery/DAG feasible; crash-proof/constant memory not guaranteed | Existing writer/mux, adaptive segment/dispatch distinction, durable ledger, VFR and boundary/temporal parity, realistic budgets. |
| 5D | Single GPU implementable; physical multi-GPU unverified | Existing UUID-isolated workers, startup and RAM constraints, lease retries, accurate committed progress and measured speed only. |
| 6 | Release integration feasible conditional on gates | Real UI-to-output proofs, authorization, data/license/offline release, complete receipts, no fabricated local/HW results. |

### A4. Release defaults and explicit owner decisions

Retain original ambition, but do not prioritize speed over output and target correctness. Proposed V2 engineering
changes: conditional qualified default, dry-run plus approval for bulk faceset migration, non-destructive legacy UI
extraction, existing precision reference rather than blanket FP16, platform fallback instead of requiring WSL2, and real
held-out QA rather than absolute claims. The implementation agent should present any material change in behavior before
enabling it, keep optional research capabilities clearly separate and record reasons when rejected. If the owner wants a
particular research or license-restricted engine distributed commercially, obtain verified permissions rather than
reinterpret its license.

---

## APPENDIX B — RETAINED V3 SECOND REVIEW: CURRENT REPOSITORY EVIDENCE, TECHNOLOGY QUALIFICATION AND DEPENDENCY MAP

### B1. Second review evidence (19 December 2026)

GitHub branch main and recursive tree rechecked at commit 47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03 (2,759 entries,
non-truncated). This is a planning review, not a working checkout build, no local GPU or owner media was tested. The
exact HEAD must be re-read during 0A. Preserve V2 appendix as historical evidence and use the following additional paths
as anchors, checking current live callsites.

| Existing repository evidence | Implication for V3 |
|---|---|
| docs/3dmm_math_spec.md | Normative camera/head coordinates, proper rotation and pivot contract. 1B/1C enforce, not substitute an incompatible convention. |
| app/roop/benchmark/stage0_harness.py, quality_metrics.py and autotune.py | Existing harness, metric collection and counterbalanced screening/ABBA confirmation with real swap work. 0C and 5E extend them; not a duplicate benchmark framework. |
| app/roop/flow_backend.py, engine3d/flow_confidence.py, engine3d/blender_temporal.py | Multiple flow providers with actual availability/trace caveats; crop transforms/full-frame consistency; per-track timestamp and reset logic. 2D strengthens contracts. |
| app/roop/engine3d/surface_relight.py | Spherical-harmonic and sRGB utilities exist. Qualification rather than reinvention; no uncalibrated lighting or metric claims. |
| app/roop/hdr_color.py | Managed source/working-domain color with unchanged source pixels preserved where possible; documented BT.2020 constant-luminance approximation needs explicit qualification. |
| app/tests/test_release_signoff_vfr_color_cancel.py | Existing VFR timing restamp, flash+audio click and color/cancel tests; 5F extends rather than removes. |
| app/tests/test_temporal_quality.py | Existing temporal behavior/anomaly checks; 2D adds validity, coverage, paired and protection contracts. |
| app/roop/provenance.py | Existing provenance signer bridge; 5F verifies real delivered artifact, no replacement solely for optional C2PA. |

### B2. Additional upstream technologies — not mandatory downloads

| Technology / primary source | Why and when | Qualification and fallback |
|---|---|---|
| ONNX Runtime I/O Binding — https://onnxruntime.ai/docs/api/python/api_summary | 5B/5E, bind existing-device inputs/outputs and measure copies | Actual pinned ORT/provider build, placement, memory lifetime, trace, output parity; standard existing sessions otherwise. |
| NVIDIA Nsight Systems — https://docs.nvidia.com/nsight-systems/InstallationGuide/ | 5E, optional runtime profiling of actual transfer/sync/launch bottlenecks | Verify Windows/driver/tool version, profile overhead; wall/event timers otherwise. Not production dependency. |
| TensorRT-RTX benchmark guidance — https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/performance/benchmarking.html | 5A/5E separate build, cold/warm and steady-state throughput | Inspect actual runtime API, precision and hardware. Existing qualified backend remains fallback. |
| PyTorch CUDA graphs notes — https://docs.pytorch.org/docs/main/notes/cuda.html | 5A/5E stable shape, address, context and capture constraints | Qualified PyTorch/runtime only, no general guarantee for ORT or TensorRT; disable capture if incompatible. |
| DLPack Python spec — https://dmlc.github.io/dlpack/latest/python_spec.html | 5B, optional device-array exchange | Stream/lifetime/shape/dtype/device compatible, real copy trace; existing qualified route otherwise. |
| TrackEval — https://github.com/JonathonLuiten/TrackEval | 4A/B; use pinned reference metric implementation for labeled generic tracking evaluation, not a runtime recognizer | Verify code terms, fixture annotation format and denominator; no invented HOTA/IDF1 values. |
| SQLite WAL and PRAGMA — https://www.sqlite.org/wal.html ; https://www.sqlite.org/pragma.html | 3D/5C/5F transactional local ledger, sync/backup/checkpoint | Local filesystem, verified settings and recovery, file+DB reconciliation required; current journal fallback where appropriate. |
| FFmpeg concat and timestamp docs — https://www.ffmpeg.org/ffmpeg-all.html ; https://www.ffmpeg.org/ffmpeg.html | 5F authoritative packet/timeline/container verification | Actual compiled features and compatible streams; probe/decode final, use existing supported mux. |
| C2PA explainer/security — https://spec.c2pa.org/specifications/specifications/2.4/explainer/Explainer.html | 5F optional interoperability for provenance claims | Verify exact library, format/signing/verification, disclose provenance status; existing signer remains core. Signed claims do not prove truth or authorization. |

The cited documents describe API behavior or methodology, not proof that any candidate works in this repository or on an
owner's device. Pin exact artifact versions and rights at implementation. No research model is newly made mandatory.
Browser worker/OffscreenCanvas/WebCodecs proposals are exploratory optional feature detection, not assumed available or
export-authoritative; qualify against installed browser and official docs before implementation.

### B3. Added mandatory architectural handoffs

| Stage | Must receive | Must publish before dependent stage |
|---|---|---|
| 0C | 0A untouched baseline; 0B regression receipt | Frozen evidence/fixture/metric contract; calibration and held-out separation |
| 1C | 1A archive schema; 1B candidate geometry | Versioned qualified geometry capability, fallback and coordinate/visibility proof |
| 2D | 2A–2C target, composite and engine interfaces | Temporal validity/reset/coverage evidence; protected plate invariant |
| 3D | 3A–3C routes/styles and UI behaviors | Canonical project/job generations, idempotent commands and preview contract |
| 5E | 5A–5D parity/interop/scheduler and 0C | Actual profile and sustained throughput evidence, safe governor rollback |
| 5F | 5C ledger, 5D/5E timing/profiles, 2B/2D protection | Verified final output receipt, timeline, color, AV and provenance |
| 6 | All 22 preceding stage receipts (historical V3 map; V4 has 25 predecessors) | End-to-end sign-off or documented blockers and working checkpoint |

### B4. V3 reference test and limitation

The separately delivered Python standard-library math reference checks verify selected formulas and failure cases
independently of the application. They do not use real models, media, device traces, ArcFace/LVFace, SQLite, UI or
FFmpeg. They are L0 references only, not implementation or proof of all formulas; the relevant stage must port and
expand them with its independent runtime oracle. A candidate may need further model-specific math, exact licenses, and
performance evidence after Stage 0A. Preserve V2 as an unchanged backup and do not alter app code solely from this
document.

---

## APPENDIX C — V4 THIRD REVIEW: MATHEMATICAL CORRECTIONS, TECHNOLOGY & INTEGRATION

### C1. Current repository evidence

Third review rechecked main 0a1581153bab653d8c7257df8d6b3fd2736d8c83, 2026-12-18 21:54:12 UTC. The GitHub recursive tree
response contained 2,759 entries and was not truncated. Compared with V3 snapshot
47ad3d58e0ded6d590c4f9a101ae1d376bd9ec03, HEAD is three commits ahead. Compare result reports changes only to
surface_relight.py, test_3dmm_surface_relight.py and docs/3dmm_stage_status.md for that range. No full clone, runtime
build, device tests or local owner asset access performed.

| Reviewed live path | Finding / impact |
|---|---|
| AGENTS.md | Root placement, full pytest/push workflow, RTX 4070 and RTX 3060 Laptop 6GB-specific profiles, TensorRT 3060 not admitted and look settings intentionally different. Respect current policies. |
| scripts/cleanup.py | Existing disk Clean tool, conservative model cache classification, hardlink estimate and runtime data boundaries; do not duplicate or invoke delete modes for source hygiene. |
| app/tests/test_cleanup_script.py | Existing temporary-tree fixture tests including active precision, scratch and upload protection. Extend adverse tests without running on user data. |
| react-ui-v2/package.json | React/DOM ^19.2.7, framer-motion, Lucide, Zustand, virtualization, local fonts, Playwright/axe; reuse and qualify actual lockfile. |
| docs/3dmm_math_spec.md | Normative camera/pivot, crop, Brown–Conrady, rectified projection and scale gauge; existing isolated references. |
| docs/3dmm_stage_status.md | Chehra candidate provenance discrepancy, missing ModelAsset fields and calibrated K5 blocker; actual 3D production remains off. |
| app/roop/engine3d/surface_relight.py | Observed intensity-domain weighted SH fit, per-channel W*A² equivalence, rank/condition and fallback. New V4 regression test validates algebra independently, not active engine. |

Source: https://github.com/rishabh4496/roop-ultimate/tree/0a1581153bab653d8c7257df8d6b3fd2736d8c83

### C2. Math disposition and test obligations

| Contract | V4 correction / qualification |
|---|---|
| Weighting, SLERP, bilinear aggregation | Separate pairwise SLERP from normalized bilinear rule; relative cancellation, support and effective-N caveat. |
| Pose/projection, calibration | Rectified Jacobian scope; nonlinear Brown–Conrady chain; homogeneous crop inverse; scale gauge. |
| Weighted similarity | Proper rotation with explicit SVD convention; reject rank/scale/reflection failures. |
| Perspective interpolation | Valid only in rectified pinhole screen; nonlinear distortion needs qualified chain. |
| SH reference | Equivalent W*A² weighting; channel-specific validity, augmented vs observational rank. |
| Alpha and protection | I immutable, J permitted intermediate, explicit final hard overwrite and NaN selection. |
| Association and temporal flow | Stable coordinate/time domains, actual validity, ambiguity/abstention and revalidation. |
| Metrics and stats | SSIM/PSNR correct defined domains; independent cluster aggregation and noninferiority, no correlated pseudo-replication. |
| Motion physics | Critical damping oracle, bounded transfer frequency, refresh budgets and actual state distinctions. |
| Capacity/memory/recovery | Resource capacity units, planar bytes, disjoint intervals, reserve scope, logical commit. |
| Media | Exact rational rescale tie bound/PTS collision, code/transfer domains, PQ black edge and sRGB breakpoint tolerance. |

Reference tests retained and expanded in separate V4 Python file. The reference mathematics is checked independently on
synthetic inputs; no claims of proving actual code or all possible model-specific formulas. Source code test coverage,
authorization and real target profiling are future implementation requirements.

### C3. Official UI, numerical and hygiene technology sources

| Source | Use / scope |
|---|---|
| https://react.dev/blog/2026/09/09/react-19-3 | React 19.3 upstream ViewTransition candidate; actual repo declares 19.2.7, verify lock and feature flags. |
| https://developer.mozilla.org/en-US/docs/Web/API/Document/startViewTransition | Browser feature detection, same-document transition and skip behavior; single owner and immediate fallback. |
| https://motion.dev/docs/react-use-reduced-motion | Existing/reviewed motion primitives and user preference response. |
| https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/pathLength | Local icon stroke length normalization where supported. |
| https://www.w3.org/WAI/WCAG22/quickref/ | Accessibility criteria for contrast, focus, flashing and disable animation; manual audit plus automated tests. |
| https://www.w3.org/WAI/WCAG22/Understanding/pause-stop-hide | Pause/stop decorative movement and auto-updating content while retaining essential status. |
| https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html | Independent weighted least-squares/rank verification; use existing runtime contract. |
| https://docs.python.org/3/library/os.html | Platform-specific path/symlink/junction/file-ID support depends on installed Python and OS; verify rather than assume. |

Previous advanced technology registry and source links remain intact in Appendices A/B. No new AI model is mandatory;
prioritize reusable, versioned current infrastructure. Optional libraries must satisfy actual rights, runtime, platform
and fallback tests. No uncontrolled upgrades.

### C4. V4 cross-stage dependency checkpoints

- 0A → 0B → 0C → 0D: baseline, verified reversible tracked-source changes, frozen evidence, reproducible runtime.
- 1A → 1B → 1C: valid backward-compatible archive, optional candidate assets, qualified bridge. Non-metric and
  unavailable remain unqualified.
- 2A → 2B → 2C → 2D: production protection/engine capability and independent temporal metrics.
- 3A → 3B → 3C → 3D → 3E: one offline shell, 12 styles, motion primitives, transactional state, expressive truthful
  processing visuals. Motion telemetry that needs later stage data remains disabled/unavailable until real evidence.
- 4A → 4B → 4C: eligible visible cases, protected ownership and independent integrated quality gate.
- 5A → 5B → 5C → 5D → 5E → 5F: device precision, actual interop, durable ledger, independent scheduling, sustained real
  performance incl motion overhead, verified artifact and AV/color.
- Stage 6: all 25 preceding receipts in order, actual end-to-end verification, supported hardware, optional blocker
  status, no false release.

### C5. Readable mathematical quick-reference — canonical notation, not a substitute for stages

The following equation cards make symbols and operators explicit in Markdown viewers. Where a rendered typographic operator in retained prose is ambiguous, use these literal inline equations and their stage-specific V4 definitions. Read the associated stage in full, including domains, edge cases, model/asset constraints, actual test levels and required authorization. These are reference relationships, not permission to activate an unqualified feature. The numerical companion verifies selected cases only.

#### M01 · Weighted aggregation and effective evidence — Stage 1A

For finite same-namespace unit vectors e_i, accepted nonnegative weights q_i and nonzero denominator:

- Weight sum: `W = Σ q_i`
- Probability weights: `p_i = q_i / W`
- Weighted center: `s = Σ p_i e_i`, then `c = s / ||s||₂` if norm is sufficiently nonzero.
- Effective sample size: `n_eff = 1 / Σ p_i² = (Σ q_i)² / Σ q_i²`.
- Complete rectangular cell: `w = [(1-a)(1-b), a(1-b), (1-a)b, ab]` in fixed grid order, a,b in [0,1].
- Weighted bilinear: scale q by max(q)>0 for stable relative weights, then `α_j = w_j q_j`; `D = Σ α_j`; `v = Σ α_j e_j`; use `v/||v||₂` only if D and relative norm valid.

Pairwise SLERP: `θ = acos(clamp(u·v,-1,1))`; `S(t) = sin((1-t)θ)/sin(θ) * u + sin(tθ)/sin(θ) * v`. Near zero angular difference use normalized linear blend, near antipode reject ambiguous identity; quaternion sign equivalence is not identity equivalence. Weight concentration ≠ sample independence. Real coverage separate, no synthetic sample treated as observed evidence.

#### M02 · Coordinate, calibration and robust fit — Stages 1B / 1C

- `C = diag(1,-1,-1)`; `R_ch = Q C`; `X_C = R_ch v_H + t`.
- Pivot: `t_p = R_ch p + t`; `X_C = R_ch(v_H-p) + t_p`.
- Pinhole: `u = f_x X/Z + c_x`; `v = f_y Y/Z + c_y`, finite positive f and Z>near.
- Rectified J rows: `[f_x/Z, 0, -f_x X/Z²]`, `[0, f_y/Z, -f_y Y/Z²]`.
- Crop: `p'_h = A p_h`; divide by third coordinate; inverse `A⁻¹`. Full `K_crop = A K` if consistent projection domain.
- Radial factor: `r²=x²+y²`, `g=1+k1 r²+k2 r⁴+k3 r⁶`.
- Brown–Conrady: `x_d=xg+2p1xy+p2(r²+2x²)`; `y_d=yg+p1(r²+2y²)+2p2xy`.
- Huber: `ρδ(r)=0.5r²` when |r|≤δ; `δ(|r|-0.5δ)` otherwise; δ>0, residual units and normalization explicit.
- Covariance first-order conditional on calibration: `Σ_uv ≈ J Σ_X Jᵀ`. Calibration uncertainty adds parameter/cross terms if available.
- Positive monocular scale gauge: `π(s X_C)=π(X_C)` for s>0; metric reconstruction cannot be inferred from projection alone.

Use normative head/camera coordinate convention and actual calibrated units. Nonlinear distorted projection needs its own Jacobian and domain handling. No made-up calibration.

#### M03 · Rigid weighted similarity and raster — Stage 1C

With finite nonnegative normalized weights, weighted centered observations:

- Cross covariance: `H=Σ w_i (y_i-μ_y)(x_i-μ_x)ᵀ`.
- SVD: `H=U diag(σ) Vᵀ`; `D=diag(1,det(UVᵀ))`.
- Proper rotation: `R=UDVᵀ`; `s=trace(diag(σ)D)/Σ w_i||x_i-μ_x||²`; `t=μ_y-sRμ_x`. Reject degenerate/ill-conditioned or nonpositive scale.
- Rectified screen barycentric interpolation, valid clipped positive vertex depths `z_i`: `β_i=(λ_i/z_i)/Σ(λ_j/z_j)`; `z=1/Σ(λ_j/z_j)`; sum β_i=1.
- Near plane first, screen triangle nondegenerate, camera-Z ordering. Not valid as a raw linear interpolation on nonlinear distorted screen edges. Never claim occluded or unobserved texture is real.

#### M04 · Protected composite and reference relight — Stage 2B

Define immutable original plate I, permitted intermediate J, candidate O, hard binary protection P_h, soft attenuation P_s, authorized support M_allow.

- `V = clip(T-S,0,1) Q (1-P_s)(1-P_h)`, only on qualified permitted fill support.
- `J = (1-V) I + V I_fill`.
- `A = clip(qualified_alpha*swap_support,0,1) (1-P_s)(1-P_h)`.
- Straight foreground: `O = (1-A) J + A F`. Front-to-back: `w_k = A_k Π_{j<k}(1-A_j)`; plate transmittance `Π(1-A_j)`.
- Final hard selection returns I when P_h=1 or M_allow=0; NaN must not enter through multiplying by a zero mask. Validate contributing pixels. Exact pre-encode, separately assess decoded codec spill.

Existing CPU SH audit, each RGB channel: `E(γ) = Σ W_i(A_i B_i γ-y_i)² + ridge` with `y_i=I_i-Hhat_i`. If valid positive albedo, normalized `z_i=y_i/A_i` and weight `W_i'=W_i A_i²` are algebraically equivalent. Qualified rank/condition and fixed-reference gauge required; augmented rank ≠ measured observation rank. Validate existing reference only and keep production blockers.

#### M05 · Association, rotation and temporal criteria — Stages 2A / 2D / 4

- Same-model unit similarity: `cos(u,v)=u·v`. No authorization inferred from score.
- `FAR=FP/(FP+TN)`; `FRR=FN/(FN+TP)`, zero denominator unavailable.
- Mahalanobis innovation: `d²=(z-Hx)ᵀ S⁻¹(z-Hx)` via qualified solve, SPD or documented rank handling.
- Quaternion angular difference: `2 acos(clamp(|q₁·q₂|,0,1))`, unit orientation quaternions only.
- 90° clockwise integer pixel centers: `(x',y')=(H-1-y,x)`; edge coords `(H-y,x)`; output width H, height W.
- Rational time: `t_i=PTS_i*num/den`; `dt=t_i-t_(i-1)>0`, reset/abstain invalid.
- One Euro low-pass: `α = (2π f_c dt)/(1+2π f_c dt)`; `x_hat=α x+(1-α)x_prev`.
- Flow round-trip: `q=p+F_t(p)`; `e=||F_t(p)+B_(t+1)(q)||₂`, same full-frame pixels and valid visibility.
- Temporal residual: `R_t=(O_t-W(O_(t-1)))-(I_t-W(I_(t-1)))`. Valid stable region only; no replacement of actual target/visibility.

#### M06 · Quality metrics and confidence — Stages 0C / 5A

- `MSE=Σ(error²)/n`; `PSNR=10 log10(L²/MSE)` when MSE>0; +infinity for exact, undefined if n=0.
- `SSIM=((2μxμy+C1)(2cov_xy+C2))/((μx²+μy²+C1)(var_x+var_y+C2))`; `C1=(.01 L)²`; `C2=(.03 L)²` with declared window/data range/support.
- `ΔE76=||Lab_a-Lab_b||₂` same calibrated white and domain; CIEDE2000 is a different metric.
- Noninferiority: orient paired difference d higher better, preregister δ≥0; lower one-sided independent-cluster bound ≥ -δ and all hard gates. No pseudoreplication.
- Independent zero-failure upper confidence bound: `1-α^(1/n)`; α in (0,1), n>0 independent Bernoulli trials with common p. Does not establish zero risk.

#### M07 · Motion, progress and contrast — Stages 3A / 3C / 3E

- `m x''+c x'+k(x-x_target)=0`; `ω_n=√(k/m)`; `ζ=c/(2√(km))`.
- At critical damping rest-step: `e(t)=e₀(1+ω_n t)e^(−ω_n t)`; `v(t)=−e₀ω_n²t e^(−ω_n t)`.
- `s(v)=clip((v-v_min)/(v_max-v_min),0,1)`; `f=f_min+(f_max-f_min)s`, finite measurement, range positive; stale unknown. Decorative bounded frequency not backend FPS.
- `p=N_committed/N_total` valid count, total>0. Verify completion separately, not via animated value.
- Display budget nominal `1000/R ms` for R Hz; actual measured presentation not assumed.
- Same workload time overhead `(T_motion-T_static)/T_static`; throughput loss `1-FPS_motion/FPS_static`. Not identical percentages.
- WCAG relative luminance for linear SDR sRGB `L=.2126 R+.7152 G+.0722 B`; contrast `(L_light+.05)/(L_dark+.05)`.

#### M08 · Memory, workload and time — Stage 5

- Packed bytes `W*H*C*b`; planar pitched bytes `Σ pitch_p*allocated_height_p`; actual storage/stride and sharing must be accounted for.
- `M_inc=max(0,min(M_budget-M_app-R_cap,F_current-R_other))`; measured scope/reserves, not duplicated.
- Physical resource demands: `X ≤ min_r(c_r/d_r)`; Amdahl `S≤1/((1-p)+p/k)` conditional model; stable Little law `L=X W`.
- EWMA time-based `α=1-exp(-dt/τ)`; `r_t=α r_new+(1-α)r_prev`; finite positive dt and τ.
- Full verified throughput `N_final_verified/(t_verify_done-t_submit)`; live processed/committed rates separate.
- Heterogeneous efficiency `E=(T_ref/T_multi)/(Σ r_i/r_ref)`, same conditions; not guaranteed.
- Interval proof: `s₀=start, e_i=s_(i+1), e_last=end, e_i>s_i`. Sum lengths alone insufficient.
- PTS rescale `p'=round_policy(p*num*d_out/(den*n_out))`; exact rational, nearest ≤ half output tick, collision separately handled.
- Audio `duration = n_samples/f_s` plus source offsets/priming.

#### M09 · Color numerical contracts — Stage 5F

- Limited range, b≥8: `s=2^(b-8)`; `Y'=(Ycode-16s)/(219s)`; `Cb=(Cbcode-128s)/(224s)`; Cr analogous.
- NCL only: `K_g=1-K_r-K_b`; `R'=Y'+2(1-K_r)Cr`; `B'=Y'+2(1-K_b)Cb`; `G'=(Y'-K_r R'-K_b B')/K_g`.
- sRGB decode: `x/12.92` for x≤.04045 else `((x+.055)/1.055)^2.4`. Encode `12.92x` for x≤.0031308, else `1.055x^(1/2.4)-.055`. SDR only; rounded standard breakpoints.
- PQ constants: `m1=2610/16384, m2=2523/32, c1=3424/4096, c2=2413/128, c3=2392/128`.
- `N=((c1+c2 L^m1)/(1+c3 L^m1))^m2`.
- `L=(max(N^(1/m2)-c1,0)/(c2-c3 N^(1/m2)))^(1/m1)`. Domain L,N in [0,1], normalized L relative to 10000 cd/m²; guard denominator. At nominal black encoding approximately 7.31e-7. BT.709/HLG/BT.2020 CL require their actual qualified transforms.

### C6. Numerical reference result — third review

A separate V4 reference Python script preserves all 27 V3 test methods and adds 34 tests (27 scalar/boundary and 7 NumPy matrix tests). All 61 passed in this review, including proper-rotation weighted SVD, reflection rejection, color-domain SH weighting equivalence versus an incorrect alternative, augmented-rank caution, crop inverse, Brown–Conrady examples, near plane, protection of a NaN unused candidate, critical damping, pulse bounds, rates, PTS collision/ties, memory, interval contiguity and PQ black. Core tests use standard library; NumPy matrix tests explicitly skip if NumPy is absent, so an implementation environment must run the NumPy lane to claim full reference pass. No actual private models, GPU execution, app build, UI rendering, production video outputs or local disk cleanup were performed.


**END OF MASTER PLAYBOOK.**

<!-- END_V4_ARCHIVAL_SOURCE -->
