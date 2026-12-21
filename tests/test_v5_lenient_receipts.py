"""Lenient-gate receipts for the V5 stage-ledger validator (V5_LEDGER_PY semantics)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v5val", ROOT / "scripts/verification/validate_v5_stage_ledger.py")
val = importlib.util.module_from_spec(spec)
spec.loader.exec_module(val)

GOOD_GATE = {"decision": "PASS", "command": "pytest x", "exit": 0, "passed": 3, "failed": 0, "skipped": 2, "level": "L1"}


def receipt(**over):
    base = {"id": "P0A", "receipt_mode": "lenient", "status": "PASS_WITH_LIMITS", "changed_paths": ["a.py"],
            "carried_forward_unverified": ["GPU soak NOT_RUN"], "gates": {"unit": dict(GOOD_GATE)}}
    base.update(over)
    return base


def check(rec, root):
    return val._validate_lenient_receipt("P0A", rec, root)


def test_pass_with_limits_skips_and_unverified_gate_accepted(tmp_path):
    rec = receipt(gates={"unit": dict(GOOD_GATE), "soak": {"decision": "UNVERIFIED", "reason": "no GPU"}})
    assert check(rec, tmp_path) == []


def test_single_agent_reverified_and_optional_hashes_absent(tmp_path):
    assert check(receipt(reverified_from_prior_run=True, reviewer="self", writer="self"), tmp_path) == []


@pytest.mark.parametrize("patch,needle", [
    ({"status": "FAIL"}, "not an accepted pass"),
    ({"status": "UNVERIFIED"}, "not an accepted pass"),
    ({"gates": {"unit": {**GOOD_GATE, "exit": 1}}}, "nonzero exit"),
    ({"gates": {"unit": {**GOOD_GATE, "failed": 2}}}, "failed test count"),
    ({"gates": {"unit": {**GOOD_GATE, "decision": "FAIL"}}}, "failed gate"),
    ({"gates": {"unit": {**GOOD_GATE, "skipped": -1}}}, "skipped count"),
    ({"gates": {}}, "non-empty mapping"),
    ({"changed_paths": "a.py"}, "changed_paths"),
    ({"carried_forward_unverified": None}, "carried_forward_unverified"),
    ({"contract_sha256": "zz"}, "contract digest"),
])
def test_genuine_failures_still_block(tmp_path, patch, needle):
    assert any(needle in e for e in check(receipt(**patch), tmp_path))


def test_log_hash_checked_only_when_supplied(tmp_path):
    (tmp_path / "log.txt").write_bytes(b"ok\n")
    digest = hashlib.sha256(b"ok\n").hexdigest()
    ok = receipt(gates={"unit": {**GOOD_GATE, "log_path": "log.txt", "log_sha256": digest}})
    assert check(ok, tmp_path) == []
    bad = receipt(gates={"unit": {**GOOD_GATE, "log_path": "log.txt", "log_sha256": "0" * 64}})
    assert any("tampered" in e for e in check(bad, tmp_path))
    trav = receipt(gates={"unit": {**GOOD_GATE, "log_path": "../log.txt", "log_sha256": digest}})
    assert any("tampered" in e for e in check(trav, tmp_path))


def test_ledger_accepts_lenient_receipt_and_either_playbook_hash(tmp_path):
    manifest = ROOT / "docs/audits/2027-v5/evidence/v5-stage-manifest.json"
    rec = receipt()
    rp = tmp_path / "P0A.json"
    rp.write_text(json.dumps(rec))
    for playbook in val.PLAYBOOK_SHAS:
        ledger = {"schema_version": 2, "playbook_sha256": playbook, "manifest_sha256": val._sha(manifest),
                  "next_stage": "P0B", "deferred_worktree_paths": [],
                  "stages": [{"stage_id": "P0A", "receipt": "P0A.json", "sha256": val._sha(rp)}]}
        lp = tmp_path / "ledger.json"
        lp.write_text(json.dumps(ledger))
        result = val._validate(lp, manifest, tmp_path, reconcile_git=False)
        assert result.valid and result.next_stage == "P0B", result.errors
    rec["status"] = "FAIL"
    rp.write_text(json.dumps(rec))
    ledger["stages"][0]["sha256"] = val._sha(rp)
    lp.write_text(json.dumps(ledger))
    result = val._validate(lp, manifest, tmp_path, reconcile_git=False)
    assert not result.valid and result.next_stage == "P0A"
