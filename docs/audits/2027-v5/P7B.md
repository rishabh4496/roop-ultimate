# P7B — Verifiable synthetic-media disclosure and content binding

**Evidence-backed status: `PASS_WITH_LIMITS`**

## Implementation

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
