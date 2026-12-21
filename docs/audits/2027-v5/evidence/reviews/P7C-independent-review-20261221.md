# P7C independent review — 2026-12-21

**Decision: `PASS_WITH_LIMITS`** for the reviewed source and available tests. This is an independent review artifact, not a P7C receipt or ledger update. The stale manifest allowance is a non-blocking reconciliation note for the current lenient receipt path.

**Reviewer:** `/root/p7c_independent_baseline_review`  
**Writer:** `/root/p7c_update_transaction`  
**Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`

## Verification

The manifest-pinned P7C command passed **75 passed, 1 skipped**:

```text
python -m pytest app/tests/test_update_manager.py app/tests/test_update_health.py app/tests/test_update_manifest_head.py app/tests/test_update_check_route.py -q
```

Both `python tools/gen_update_manifest.py --check` and `python tools/gen_update_manifest.py --check-working-tree` passed. The saved admission/lock/project/queue supplemental run passed **72 tests**. An expanded supplemental run during this review reported **116 passed**, and `app/tests/test_p7_gen_sbom.py` reported **9 passed**; those two outputs remain in the review session transcript and have no separate persistent log. No tests were running at review completion.

Persistent logs and hashes:

| Evidence | Result | SHA-256 |
|---|---:|---|
| [P7C required update tests](../P7C-required-update-tests-final-20261221-resume.log) | 75 passed, 1 skipped | `04bcb7f021a24b8ac4ba85b5f7c3ea95b1af96e15ce15aeb0f80045238aace6d` |
| [P7C manifest checks](../P7C-manifest-checks-final-20261221-resume.log) | HEAD and working tree passed | `b4d200f7d4bf78bd2d784dc899ffd9165fb6b7db21529d81a222f1cde671dc34` |
| [P7C admission, lock, project and queue tests](../P7C-admission-lock-project-queue-final-20261221-resume.log) | 72 passed | `fd0932847f5bd520361556665633512a19abfad6619e936c532ec0b0eae094e3` |

## Reviewed source snapshot

These four source hashes were identical before and after the test runs:

| Path | SHA-256 |
|---|---|
| `update.js` | `0683b395139f02c434f6dae5a114ad6f9c900dc29cca63ab4f6677d32af8a549` |
| `app/update_manager.py` | `e513918073414edf0cd4af7ae223df23d08eb81aca4166623bd875e1aa3bc12a` |
| `app/tests/test_update_manager.py` | `03b8606b0d4a5a35910c4d23b953574cd57ae51d0e5b1c9d350dc4dd1e37f434` |
| `update_manifest.json` | `89d4b314938234bcd18cefecd101ed6101811ec786864da7e8301957dd8ea66c` |

## Findings

| ID | Status | Severity | Finding |
|---|---|---:|---|
| P7C-R1 | resolved | high | Pinokio now calls gated `apply` before `install_state begin`. A refused candidate therefore leaves the existing ready markers intact; the test checks this ordering and ready-state preservation. |
| P7C-R2 | resolved | medium | An already-current source creates a snapshot-backed `POST_UPDATE_STEPS` transaction, allowing Pinokio dependency/UI steps to proceed without inventing a source update. The regression verifies the mutation fence and finalization. |
| P7C-R3 | resolved | medium | If package mutation starts while current and prior SHA are equal, interrupted recovery records `RECOVERY_REQUIRED` and keeps runtime fenced; it does not treat unchanged source as proof of environment health. |
| P7C-R4 | resolved | high | Detached Ed25519 verification binds the immutable candidate SHA and canonical manifest digest, requires an allowlisted HTTPS origin, rejects unknown/revoked keys, and gates apply on `VERIFIED`. |
| P7C-R5 | resolved | high | Project resume acquires admission before checkpoint recovery/runtime loading; headless project render holds it through worker completion; queue admission precedes `PREPARING`; autotune holds a lease across the session; API thread benchmark holds a lease through worker completion; and normal CLI benchmark entry points in `run.py` acquire a lease. The supplemental admission tests passed. |
| P7C-R6 | carried_forward | low | The Gradio `start_swap` callback is protected by the generator-lifetime lease decorator. Generic decorator behavior is tested, but there is no callback-specific test invoking `start_swap`. Owner: P7C validation owner. Target: P7D, if the deprecated legacy UI remains supported. |
| P7C-R7 | carried_forward | low | `app/roop/core.py:2323–2334` retains a duplicate unguarded benchmark dispatch. Normal CLI `--benchmark` is intercepted and exits in `run.py:376–390`, and no other production `core.run()` caller was found. Owner: P7C runtime admission owner. Target: P7D, if direct `core.run()` invocation is intended to remain available. |
| P7C-R8 | carried_forward | medium | No production `ROOP_UPDATE_TRUSTED_KEYS` store, origin or publisher key is provisioned in the repository/launcher. Updates remain fail-closed until release trust is provisioned; clean-host live update evidence is `UNVERIFIED`. Owner: release operations/trust-store owner. Target: P8G. |
| P7C-R9 | carried_forward | low | `docs/audits/2027-v5/evidence/v5-stage-manifest.json` sets `P7C.clean-install-rollback.allow_unverified` to `false`, while the authoritative P7C lenient gate permits unavailable clean-host live-update evidence to be `UNVERIFIED` → `PASS_WITH_LIMITS` (playbook line 1075). This is a non-blocking reconciliation note: `bind_lenient.py` creates `receipt_mode: lenient`, and the validator dispatches that receipt to `_validate_lenient_receipt` and continues before the strict `allow_unverified` acceptance-check branch. The boolean therefore does not prevent this lenient receipt from binding. Owner: P7D manifest/validator owner. Target: P7D. |

## Limits

- No clean-host live update was run and no production publisher trust configuration is provisioned. These remain `UNVERIFIED`; publisher verification itself fails closed.
- The core benchmark duplicate is not reachable through the normal CLI path found in this review, but remains an unguarded nonstandard programmatic path.
- The SBOM generator documents a declared-input scope: Python requirement declarations, npm lock entries and registry-declared model-rights data. Installed/native dependency closure and independently verified model bytes are not established by these checks.

The reviewer made no product-source or ledger changes. Only this Markdown review and its matching JSON record are being added.
