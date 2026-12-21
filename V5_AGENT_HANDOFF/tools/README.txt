Tools for the V5 handoff (updated 2026-12-20T23:32:07Z). Run them from the WORKTREE root unless noted.
Current:
  run_pytest.py            pytest under the app venv (appends Py3.10 site-packages, asserts NumPy 1.26.4). Always use it; explicit file paths only.
  audit_stages.py          run each manifest stage's pytest commands once -> logs/<AUDIT_DIR>/<ID>.<cmd>.log (env AUDIT_DIR, default stage-audit). Known quirk: passes -k with literal quotes.
  make_specs.py            build specs/<ID>.lenient.json from specs/limits.json + those logs (supports extra_logs, exit_logs, unverified, unverified_ids, skip_ids, dir).
  bind_lenient.py          bind ONE stage (must be the ledger's next_stage); validates; restores the ledger and removes the receipt if invalid.
  make_stage_matrix.py     regenerate STAGE_MATRIX.md, SNAPSHOT.json, LEDGER_VALIDATION_CURRENT.json (reads the newest logs/full-suite-*.log).
  make_release_verification.py  regenerate docs/audits/2027-v5/RELEASE_VERIFICATION.md from ledger + receipts (--notes specs/release_notes.md).
  add_deferred.py / bind_stage.py / spec_*.json   strict-mode binding used for P0A-P2B (kept for history).
Everything else is a one-off from an earlier session: do not rerun. See ../VALIDATION_GATE.md and ../NEXT_AGENT_PROMPT.md.
