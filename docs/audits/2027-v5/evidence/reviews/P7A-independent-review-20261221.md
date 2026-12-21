# P7A independent review — 2026-12-21

**Decision: `PASS_WITH_LIMITS`**

The reviewer re-read the post-fix headless project paths and found the journal and resume defects resolved. Portable documents are loaded with recovery disabled before consent; recovery is inspected in memory after consent and the recovered scope is compared before decode or export. Journal snapshots must match the current project ID. CLI checkpoint-ID resume reaches the `resume` authorization and worker path. No high-severity default consent bypass was found.

## Findings

| ID | Status | Severity | Finding / disposition |
|---|---|---|---|
| P7A-R1 | resolved | medium | Journal recovery could rewrite a portable project before consent and accepted a foreign project ID. Recovery now follows authorization, does not persist on this path, and rejects foreign IDs. Tests cover denial, non-persistence and foreign IDs. |
| P7A-R2 | resolved | medium | CLI resume passed checkpoint JSON where `.roop` was expected. CLI now forwards the ID and loads the durable checkpoint. Targeted tests cover operation propagation and worker dispatch. |
| P7A-R3 | resolved | medium | Reused project IDs could run the durable checkpoint when a portable document supplied a different target/source scope. Render and export now compare scope before consent and after journal inspection. |
| P7A-R4 | carried_forward | medium | Hash verification is path-based; a local concurrent replacement in the narrow check-to-open interval is not atomically excluded. Carry to P8G. |
| P7A-R5 | carried_forward | low | Creating a checkpoint for a new portable project can persist local metadata before a consent denial; no portable project rewrite or media decode occurs. Carry to P8G. |
| P7A-R6 | carried_forward | low/medium | Upload batch rollback and abandoned temporary-file cleanup are not fully transactional. Accepted inputs remain referenced; cleanup must preserve those references. Carry to P8G. |
| P7A-R7 | unverified | n/a | OS-wide egress denial, OS decoder sandboxing and real remote proxy/TLS deployment were not exercised. The application-level media admission checks do not prove those boundaries. |

The reviewer did not run tests or edit files. Test results are recorded separately in the P7A evidence logs and check records.

## Supplemental API preview and decode review

The follow-up review checked the current `app/api.py` preview and sweep paths. The preview route now checks consent after processing before returning selection diagnostics, the no-source image, solo detect/mask images, and error metadata. The no-face sweep path checks after encoding its tiles and before returning them. Tests exercise revocation between initial authorization and each response class.

Both preview routes now call `_check_decode_limits_for_target()` before reading a still, animation or video frame. The sweep route maps `UploadRejected` to HTTP 400; `/api/preview` uses the existing upload-rejection handler. New wiring tests replace an admitted target with an over-limit PNG and assert that neither frame decoder is called. The reviewer confirmed this closes the pre-request replacement case. The path metadata check and decoder open remain separate operations, so a same-user concurrent replacement in that narrow interval is still carried under P7A-R4.

No High or Medium consent or decode-admission issue remained in the reviewed delta. One in-flight timing limit remains: a response that passed its final synchronous check may already be on its way when a concurrent revoke call completes; the application does not hold its consent lock through network transmission. The reviewer did not run tests; current test evidence is in the P7A logs.
