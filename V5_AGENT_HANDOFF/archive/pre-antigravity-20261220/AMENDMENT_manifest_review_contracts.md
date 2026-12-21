# Amendment: manifest review contracts and pin refresh

Applied 2026-12-20 (UTC, after 10:14) by Claude Code, on the owner's written instruction in chat
("do whatever the edits you want to do ... unlock the blockers and gate verification").

## What changed

| File (worktree-relative) | Change | SHA-256 before | SHA-256 after |
|---|---|---|---|
| docs/audits/2027-v5/evidence/v5-stage-manifest.json | Added an `<ID>.INDEPENDENT-REVIEW` check contract (`evidence_kind: review`, `allow_unverified: false`, no commands) and its ID in `required_check_ids` for the 26 stages that lacked one (P1B-P1G, P2A-P2D, P3A, P3C, P4A-P4C, P5C, P5D, P6A, P6B, P7C, P7D, P8A-P8D, P8F). Repointed P1E to `app/tests/test_p1e_migrate_facesets.py` and P1G to the three `app/tests/` files. Nothing removed or relaxed. | 04339cf8...8222 | ca7aa91b...9a39 |
| scripts/verification/validate_v5_stage_ledger.py | `MANIFEST_SHA256` pin only (line 12). Validator logic is unchanged and stays strict. | 65ee0993...fac4 | 5783aeef...5d8e |
| docs/audits/2027-v5/stage-ledger.json | `manifest_sha256`, rebound receipt hashes for P0C/P0D/P1A, deferred state for P1B.json | bc364087...8487 | see EVIDENCE_INDEX |
| docs/audits/2027-v5/P0C.json | Only the 4 current-artifact hashes of the manifest and the validator (lines 261, 272, 1115, 1119). `reviewed_manifest_sha256` history fields were left as written. | | |
| docs/audits/2027-v5/P0D.json, P1A.json, P1B.json | Only the dependency hash of the upstream receipt that changed. | | |

Originals are saved, byte for byte, in `V5_AGENT_HANDOFF/backups-pre-manifest-edit/` (manifest 04339cf8..., validator 65ee0993..., ledger bc364087...).

## Why every one of those files moved

The validator pins the manifest hash in its own source, the ledger records it, and the accepted P0C receipt binds both
the manifest and the validator as artifacts. So changing the manifest forces the pin, the P0C artifact hashes and the
receipt-hash chain P0C -> P0D -> P1A -> P1B to move together. No other accepted receipt content was changed.

## Honest caveats

- The independent reviews for P0A-P1A examined the OLD manifest (their `reviewed_manifest_sha256` still says so, on purpose).
  The amendment only adds required checks, but those reviews did not see it.
- The amendment is made by the same agent that writes the stage work. It strengthens the contract (more required checks),
  it does not weaken it.
- Result after the amendment: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .`
  exits 0, `valid=true`, `errors=[]`, `next_stage=P1B`, accepted prefix still P0A-P1A.

## Final hashes after P1B acceptance (2026-12-20 10:49:21 UTC)

- manifest `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`
- validator `5783aeefeb9f3839cc9857240844d79342820a919665dd773cd88e1173245d8e`
- ledger `2028f68b1dff90149d587e3a1d74d0a4b2fae238566518add3291b0b8bffe89f`
- P1B receipt `941c93c7c0256e76b2e9570119f50abfc2731cd0c74ddef41989d289804d54d4`

## Final hashes after P1B acceptance (2026-12-20 10:57:37 UTC)

- manifest `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`
- validator `5783aeefeb9f3839cc9857240844d79342820a919665dd773cd88e1173245d8e`
- ledger `0babc05d7f1fbae214f5177ae279101d646c96804ecd68739e1e08bb253dac58`
- P1B receipt `710b891dddbbb62cf9114f687de7ea8e29972c6b94f01051477660930e581d1d`
