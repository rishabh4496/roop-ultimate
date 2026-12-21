# P6 wiring plan: four uncalled modules

Scope: grep over `app/` excluding `app/tests` and `__pycache__`. Read-only; no code changed.
Receipts: `docs/audits/2027-v5/P6A.json`..`P6D.json` (`carried_forward_unverified`).

## Summary

| Module | Class |
|---|---|
| app/roop/render_plan.py | UNWIRED-needs-design |
| app/roop/queue_transitions.py | UNWIRED-needs-design |
| app/roop/review_events.py | UNWIRED-needs-design |
| app/roop/pts_rescale.py | UNWIRED-needs-design |

Counts: WIRED 0, UNWIRED-with-clear-site 0, UNWIRED-needs-design 4. No module is WIRED.
Only-caller-is-test-or-self: all four. `render_plan` is imported in production only by `queue_transitions`, which is itself uncalled, so it is dead transitively.
This corrects `V5_AGENT_HANDOFF/P5_P6_OPEN_ITEMS.md`, which marks G2, H1, I1 and J2 as (b) code fixes. None of the four has a one-line correct site.

## render_plan.py

| Public function | Production callers | Test callers |
|---|---|---|
| canonical_json (:45) | queue_transitions.py:11 (import, dead) | test_p6_render_plan.py |
| snapshot_hash (:52) | none | test_p6_render_plan.py |
| resolve_render_plan (:71) | none | test_p6_render_plan.py:24-50 |
| migrate_project (:116) | none | test_p6_render_plan.py |
| command_key (:135), decide_command (:140) | none | test_p6_render_plan.py |

Candidate site: `app/roop/project_io.py:243`, after `value = json.load(fh)` in `load_project` (:241).
Why not one line: `migrate_project` rejects `project_version` < 1 (render_plan.py:119-120), but `load_project` accepts version 0 today. Wiring it as-is would reject existing v0 files. `MIGRATIONS` is empty. Deciding how v0 maps to v1 is the design step.
Resolve plan_hash / command_key / decide_command: no consumer and no resume path in `distributed_render.py` or `routes_queue.py` asks for them.

## queue_transitions.py

| Public function | Production callers | Test callers |
|---|---|---|
| transition (:44) | none | test_p6_queue_transitions.py:10 |
| commit_digest (:53) | none | same |
| record_commit (:58) | none | same |
| validate_intervals (:72) | none | same |

Candidate site: `app/routes_queue.py:191` in `_set_state`, the single funnel that sets `job["state"]` for every queue transition (:185).
Why not one line: `TRANSITIONS` uses a different state vocabulary (SUBMITTED, VALIDATING, RUNNING, VERIFYING, RECOVERY_REQUIRED, ...). `routes_queue.JOB_STATES` has ten states (QUEUED, PREPARING, PROCESSING, ..., RECOVERABLE). The mapping is the open design point (P6B receipt, H1). `record_commit` needs a ledger that `distributed_render.py` does not hold; the nearest commit point is `distributed_render.py:618`, which only verifies segments.

## review_events.py

| Public function | Production callers | Test callers |
|---|---|---|
| make_event (:33) | none | test_p6_review_events.py:10 |
| append_event (:56) | none | same |
| review_queue (:73) | none | same |
| ReviewEvent (:20) | none | same |

Candidate site: none exists. `routes_queue.py` and `routes_projects.py` have no review route. The receipt (P6C) says there is no API route and no UI consumer.
Why not one line: wiring needs a new endpoint, a UI consumer, and a retention/privacy policy (P5_P6 item I3, undefined). That is a scope decision.

## pts_rescale.py

| Public function | Production callers | Test callers |
|---|---|---|
| rescale_pts (:35), rescale_all (:46) | none | test_p6_pts_rescale.py:10 |
| audio_samples_ok (:54) | none | same |
| display_metadata (:64) | none | same |
| validate_export_receipt (:94) | none | same |

Candidate site: `app/roop/finalize_output.py:396`, `result["ok"] = ...` in `finalize_render`.
Why not one line: `validate_export_receipt` expects a receipt dict (schema_version, output_sha256, frames, timebase, audio_samples, rotation, sample_aspect_ratio, color). Nothing builds that receipt. `finalize_render` returns `result` with no receipt, and `vfr_timing.retime_intermediate` (:341) handles VFR timing on its own. Producing the receipt is new code, so this is a design step. The `rescale_pts` call site also needs a decision, because no current code converts between timebases at this point.

## Suggested order

1. Decide v0 policy for `load_project` (render_plan). Then the one-line `migrate_project` call at `project_io.py:243`, plus a test in `app/tests/test_p6_render_plan.py`.
2. Write the state mapping for `_set_state` (`routes_queue.py:191`) and decide the commit ledger owner.
3. Decide whether review events ship at all (I1 and I3) before any route.
4. Decide whether finalize emits an export receipt (J2). If yes, build the receipt, then call `validate_export_receipt` at `finalize_output.py:396`.

Unverified: I did not run the P6 tests or inspect the non-`app/` callers (no non-app code imports these modules).
