# P7B independent security review — 2026-12-21

**Decision: `PASS_WITH_LIMITS`**

The independent reviewer inspected the Ed25519/JCS receipt and transaction logic, API completion ordering, and output routes. The review found no remaining failure in the reviewed transaction/routing delta. It confirmed that recovery verifies all transaction members against final bytes before publishing receipts, route verification requires the receipt to equal its signed ledger entry, only trusted and byte-verified output is labeled publishable, and internal transaction files cannot be deleted through the output API.

The reviewer made no edits and ran no tests. Test evidence is recorded separately: the exact pinned P7B command passed **21 tests**; the supplemental provenance/API access suite passed **55 tests with one skip** (the existing React build readiness check).

## Findings

| ID | Status | Severity | Finding |
|---|---|---:|---|
| P7B-R1 | resolved | medium | Stale v2 sidecars and older non-matching transaction candidates can recover from a later signed transaction matching the current bytes; route tests exercise the retry and protected ledger deletion. |
| P7B-R2 | resolved | medium | Output listing and relative/absolute output-serving paths enforce provenance status; self-signed untrusted content is not labeled publishable. |
| P7B-R3 | carried forward | medium | Verification reads a path, then streaming reopens it. A same-user replacement in that interval can make the response bytes differ from the verified bytes. Carry to P8G. |
| P7B-R4 | carried forward | low | Stale v1 sidecar recovery lacks a direct test where a valid prepared transaction restores it. Carry to P8G. |

## Limits

- No real completed-job PNG/video render was signed and served through the postpass/API/UI path; tests use local synthetic PNG fixtures.
- A local Ed25519 key proves byte integrity for that key, not publisher identity, subject consent or source rights. Rotation/revocation and C2PA are not implemented.
- Hardware is reported `UNKNOWN` when unavailable. No physical GPU, egress-denied OS, clean-install or live UI end-to-end run was performed.
- The verify-to-stream race and stale-v1 test gap remain explicit carry-forward items.
