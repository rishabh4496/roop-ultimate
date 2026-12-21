# Stage gate — LENIENT mode is now in force (2026-12-20T23:32:07Z)

The owner replaced the playbook with the Lenient-Gate Edition and said the gates are linear and lenient. Read this before the older (strict/owner-amendment) text below.

## Pass bar (from the playbook's "Lenient Gate" lines)
Core code/config deliverables in place; changed files compile; the locally runnable unit/L0-L1 tests of the stage run ONCE after the final edit with `failed == 0` (skips allowed);
unavailable GPU/media/models/Playwright/soak runs are logged `UNVERIFIED`/`NOT_RUN` in `carried_forward_unverified`; a single-agent self-review is valid; `PASS`, `PASS_WITH_LIMITS` and
`PASS_CORE_WITH_OPTIONAL_BLOCKERS` are all green; `FAIL` only for a reproducible crash, a syntax/import break, or a failing test in newly changed core code. A stage pass is not permission to ship.

## What the validator does now (`scripts/verification/validate_v5_stage_ledger.py`, SHA-256 `9107f2e30569683dc1de6e040e5d5f5911aca6f31b8c66fc07e356cad669b11f`)
- Accepts both playbook hashes (`PLAYBOOK_SHAS`: strict `23165f0a...`, lenient `95855a9b...`).
- A receipt with `"receipt_mode": "lenient"` is checked by `_validate_lenient_receipt`: status in {PASS, PASS_WITH_LIMITS, PASS_CORE_WITH_OPTIONAL_BLOCKERS}; `changed_paths` and `carried_forward_unverified` are lists; optional `base_sha`/`end_sha`/`contract_sha256` must be well-formed if present;
  `gates` is a non-empty dict; each gate decision is in {PASS, PASS_WITH_LIMITS, UNVERIFIED, NOT_RUN, NOT_APPLICABLE} (a FAIL decision is rejected), executed gates need `exit == 0`, `failed == 0`, `skipped >= 0`; `log_path`/`log_sha256` are verified only when supplied (path-traversal and tamper checks stay on).
- Receipts without `receipt_mode` keep the old strict checks (P0A-P2B).
- Unlisted product source warns (`.mjs`/`.cjs` added as source); unlisted non-source files under the worktree still ERROR (existing test `test_ledger_validator_rejects_git_changes_missing_from_receipts` requires it); `--strict` turns warnings into errors and is reserved for P8G.
- Tests: `tests/test_v5_lenient_receipts.py` (new), `tests/test_v5_stage_ledger.py`, `tests/test_v5_reference_ledger.py`: 133 passed, 1 skipped.
- Backup of the pre-change validator: `backups-pre-lenient-playbook/validate_v5_stage_ledger.before-lenient-receipts.py`.

## How a stage is bound now
`tools/audit_stages.py` (run suites) -> `tools/make_specs.py` (spec from logs + `specs/limits.json`) -> `tools/bind_lenient.py <spec>` (copy logs with sha256, write `<ID>.json`, append ledger, move this stage's deferred worktree paths, claim unowned live changes, validate; restore and delete the receipt if invalid) -> `tools/make_stage_matrix.py`.
The binder refuses a spec whose gate is FAIL or whose stage is not the ledger's `next_stage`. Do not hand-edit the ledger.

---

# Older gate text (2026-12-20, superseded where it conflicts)

# Stage gate: owner-amended policy and executable ledger behavior

All paths are relative to the worktree
`G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`.

## Owner-directed gate amendment — 2026-12-21 IST / 2026-12-20 UTC

The handoff playbook copy was amended to use risk-based, capability-scoped acceptance. A gap in an isolated optional capability must not block unrelated stage work when the capability is disabled or fails closed, the fallback is tested, and the limit has an owner and closure stage. Rights, consent, privacy/security, identity authorization, protected-pixel, data-integrity, and enabled default-path correctness checks remain hard gates. See the playbook's `Owner-directed gate acceptance clarification` for the full rule.

The amended copy SHA-256 is `205bf42b842aff7183c217cdd64e8510877b05d297539e65d14b48e9d9f08614`. The root playbook and existing ledger receipts still use SHA-256 `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`. This prose amendment alone does **not** change validator behavior. The last validator result is stale: exit 0, valid, 0 errors, 203 warnings, next P2C. If the executable contract rejects a safe, non-safety limitation, Claude Code is authorized to propose one evidence-backed manifest/validator amendment, update all pinned hashes/receipts, and run the focused validator checks. Never bypass the executable validator or rewrite old receipts silently.

## Files

| File | Role |
|---|---|
| `scripts/verification/validate_v5_stage_ledger.py` | The validator. SHA-256 `c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121` |
| `docs/audits/2027-v5/evidence/v5-stage-manifest.json` | 42 stages, their checks and required commands. SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39` (pinned inside the validator) |
| `docs/audits/2027-v5/stage-ledger.json` | Accepted stages, in manifest order, with receipt hashes |
| `docs/audits/2027-v5/<ID>.json` / `<ID>.md` | One receipt and report per accepted stage |
| `docs/audits/2027-v5/evidence/checks/` | One record per check ID |
| `docs/audits/2027-v5/evidence/logs/` | Command logs (hash-exact) |
| `docs/audits/2027-v5/evidence/reviews/` | Independent review records |
| `docs/audits/UPGRADE_CONTRACT.md` | The contract artifact every receipt hashes |

## Run it

```powershell
py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .
```

Output is JSON: `valid`, `errors`, `warnings`, `next_stage`. Exit 0 and `valid=true` are required for a formal bind. Last recorded result: exit 0, valid=true, errors 0, warnings 203, next_stage **P2C**; it is stale and not evidence that P2C passed.

## What "lenient" means (the owner's decision, 2026-12-20: "Keep it lenient")

Default mode:

- Product **source** that was listed as stage evidence and edited after review → **warning**, not error.
  "Product" = under `app/ scripts/ tools/ tests/ .github/ react-ui/ react-ui-v2/ face_engine/ portable/ web_ui/`
  or at the repo root, with a source suffix (`.py .js .jsx .ts .tsx .css .yml .yaml .toml .bat .sh`) or a
  `requirements*.txt` name.
- Files under `docs/audits` that no receipt lists → warning.
- **Data, logs, reports, check records, review records and receipts stay hash-exact** in both modes.

`--strict` turns the warnings back into errors. The owner wants `--strict` run at **P8G** (release), not before.
The owner has explicitly authorized a policy-aligned amendment when needed. Any code or manifest change must be narrowly scoped, independently reviewed, covered by focused tests, and accompanied by the full manifest/validator/receipt hash-chain update. Do not change a threshold merely to turn a known unsafe result green.

Lenient does **not** mean: claiming a test that did not run, writing your own review, inventing an owner
decision, or weakening a check.

## Accepting a stage

Tool: `V5_AGENT_HANDOFF/tools/bind_stage.py SPEC.json` (run from the worktree root). It runs every required
command, writes the log, check records, `<ID>.md`, the receipt, appends to the ledger, validates, and
**restores the ledger if validation fails**. A backup is taken in `backups-pre-manifest-edit/pre-bind-<ID>/`.

```powershell
py -3.15 G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF/tools/bind_stage.py G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF/tools/spec_P1G.json
```

Spec shape (copy `tools/spec_P1F.json`):

```json
{
 "stage": "P1G", "summary": "...", "owner": "P1G asset owner",
 "tiers": {"L0": "PASS"},
 "changed_paths": ["..."], "consumers": ["file:symbol"],
 "checks": {"<CHECK_ID>": {"status": "PASS|PASS_WITH_LIMITS|UNVERIFIED", "summary": "...", "paths": []}},
 "review": "docs/audits/2027-v5/evidence/reviews/<ID>-independent-review-<date>-ledger.json",
 "limitations": ["..."], "fallback": "...", "rollback": "...",
 "writer_model": "<model that wrote the code>", "reviewer_model": "<model that reviewed>"
}
```

`tiers` lists only tiers you really have evidence for; the rest become UNVERIFIED.

## Review record (must be written by someone other than the writer, before binding)

`<name>.json` plus a `<name>.md` companion:

```json
{"reviewer_id": "...", "writer_id": "...", "decision": "PASS|PASS_WITH_LIMITS|FAIL",
 "scope": "files and SHA-256 reviewed",
 "findings": [{"status": "resolved|carried_forward|blocked", "summary": "...", "paths": ["..."],
               "owner": "...", "target_stage": "P8G"}]}
```

## Rules the validator enforces (learned by failing them)

1. Stages are accepted only as a prefix of manifest order; dependencies must be accepted.
2. `contract_sha256` = hash of `docs/audits/UPGRADE_CONTRACT.md`, which must also appear in a writer assignment path.
3. Each conditional tier needs exactly one `tier_evidence` record.
4. A path already owned by an earlier stage keeps the same owner string.
5. Each acceptance entry's `command_ids` equals the contract's `required_command_ids`.
6. A supporting artifact backs only one check.
7. `UNVERIFIED` is allowed only where the contract has `allow_unverified: true`, with `owner` = an assignment
   role, a later `target_stage`, and a limitation containing `UNVERIFIED <check_id>`.
8. Any skipped test or `PASS_WITH_LIMITS` requires explicit limitations.
9. Changed files that no receipt owns must be listed in `deferred_worktree_paths`
   (`tools/add_deferred.py <worktree> <stage> "<owner>" "<reason>" <paths...>`); rows owned by the stage
   being accepted are removed by `bind_stage.py`.
10. Command logs start with `COMMAND:`, `CWD:`, `EXIT=` (optional `ENV:`), UTF-8 without BOM.

## Playbook disposition words

`PASS` means the enabled supported path passed all mandatory checks. `PASS_WITH_LIMITS` permits ordered
progress when the minimum safe core path and its executed mandatory checks pass, while a bounded capability
is disabled/unqualified or external evidence is unavailable and explicitly assigned for later closure. It
does not certify the missing capability. `FAIL` is a reproducible enabled default-path defect or hard
invariant violation. `BLOCKED` is limited to an affected capability with a verified critical risk and no
safe fallback, or missing indispensable authorized input. `UNVERIFIED` means evidence did not run or did
not establish its claim. Evidence levels L0 (math/static) → L1 (unit/mock) → L2 (synthetic integration) →
L3 (real app, real artifact, real backend) → L4 (held-out authorized clips) → L5 (hardware soak). A mock
never substitutes for L3–L5; unavailable L3–L5 evidence only blocks the capability whose qualification
depends on it.

## One-off tools: do not rerun

`patch_manifest.py`, `repin_p0c.py`, `rebind_p0c_lenient.py`, `rebind_p1a.py`, `rebind_p1b.py`,
`register_p1b.py`, `write_review_final.py`, `fix_mode.py`, `run_final.py`, `cascade.py` are history from
earlier sessions. History of the manifest amendment: `AMENDMENT_manifest_review_contracts.md`.
