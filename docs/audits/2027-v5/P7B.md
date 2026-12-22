# P7B — Verifiable synthetic-media disclosure and content binding

**Evidence-backed status: `PASS_WITH_LIMITS`**

## Follow-up, 2026-12-23 (branch `v5-p7b-disclosure`)

**Status: `PASS_WITH_LIMITS`.** The stage below was already built. This pass compared it with the packet again and had a second agent attack it.

### Fixed

| Finding | Severity | Fix |
|---|---|---|
| Platform export, Editor transform and upscale, and both joins wrote files with no receipt, so the app refused to open them (409) | high (broken feature) | they are signed by `sign_derived`; export and join require every input to be signed by a trusted key, before and after the copy is made |
| A planted job record could recurse without end and break the output list | medium | recovery runs once |
| An empty or short key file made every check fail | medium | a damaged key stops signing, not checking |
| Checking a changed file removed its receipt | low | a receipt is tried beside the old one and replaces it only if it verifies with a trusted key |
| A receipt with two `schema` fields was read as a legacy one | low | duplicate fields are rejected |
| No rotation or revocation | gap | trust list beside the key (`docs/EXPORT_CONTRACT.md`); a damaged list trusts nothing and stops signing |
| Checks running together could refuse a file while a receipt was being restored | low | recovery is serialised |
| "Check this file" said the same thing for most failures | gap | one sentence per status |

The carried limit below about the serving replacement race is out of date: output is verified and streamed from one open handle.

### Checks

- Backend suite (non-GPU), all 715 test files: 10,273 passed in parallel parts; 11 failed there (Windows temporary-folder cleanup, and one file that collided with the render-lock tests). Those 5 files then pass in one process (200 passed, 1 skipped).
- 29 videos rendered on the RTX 4070 in earlier stages all verify with their exact bytes; flipping one bit or adding one byte gives `CONTENT_MISMATCH`.
- The reviewing agent (not the author) re-ran its probes; the trust-list and concurrency probes were run again after the last fixes.

### By design

- Editor transform and upscale sign any file you give them: the receipt says this PC made these bytes, not that the input was genuine.
- A join whose length check fails is still signed, so it can be opened and looked at; the failure is reported.
- A public key added to the trust list by hand is trusted. Writing that file needs this user account.
- A file signed again with a new key shows as signed by an untrusted key on PCs that know only the old one.

### Still open

- Signing the same file twice at once can fail with a Windows access error (nothing false is reported).
- `face_engine` is a separate product and still writes its own v1 record; that record is never reported as verified.
- `UNVERIFIED`: a render and signature started from the page (needs the owner's permission in the app), egress-denied OS run, C2PA, clean install. The key file relies on the permissions Windows gives the user profile.

## Implementation (first pass)

- Added RFC 8785 canonical JSON and Ed25519 detached receipts in `app/roop/provenance_v2.py`, using a per-install local signing key and an explicit distinction between trusted and valid-but-untrusted keys.
- Receipts bind the exact final output bytes, byte count and supported container. Existing v1 metadata is reported as legacy-only.
- Core image and video publication uses v2 receipts. API rendering defers receipt creation until after postpasses, verifies the completed output transaction, and fails before `COMPLETED` if receipt publication or verification fails.
- Output listing and output-serving routes verify receipt status. A signed PREPARED/COMMITTED transaction ledger supports crash recovery across multi-output jobs; incomplete or tampered output is not presented as a completed verified publication.

## Verification

| Evidence | Result |
|---|---|
| Exact manifest command: `python -m pytest tests/test_stage22_nle_vfx_provenance.py app/tests/test_output_route_layout.py -q` | **21 passed, 0 skipped, 0 failed** |
| Supplemental command: `python -m pytest app/tests/test_p7_provenance_v2.py app/tests/test_api_access.py -q` | **55 passed, 1 skipped, 0 failed** |
| Independent security review | **PASS_WITH_LIMITS** |
| Real completed-job image/video signing and serving | **UNVERIFIED** |

The final test logs are in `V5_AGENT_HANDOFF/logs/stage-audit-r2/` and will be copied into the ledger evidence bundle by the binder. The manifest is hash-pinned and its P7B playbook line anchors remain stale; no manifest edit was made. The current P7B playbook section is lines 1052–1064.

## Carried limits

- Output serving verifies a path before the streaming generator reopens it, leaving a narrow same-user replacement race. Carry to P8G.
- The stale-v1-sidecar recovery branch lacks a direct regression test. Carry to P8G.
- Unit fixtures are synthetic local PNGs; no real completed-job image/video render, API/UI end-to-end, GPU, clean-install or egress-denied OS run was performed.
- Local self-signing is not publisher authentication and does not prove consent or lawful source rights. Rotation/revocation and C2PA are not implemented. Hardware is reported `UNKNOWN` when unavailable.
