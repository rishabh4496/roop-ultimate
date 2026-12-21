import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/verification/validate_v5_stage_ledger.py"
spec = importlib.util.spec_from_file_location("v5ledger", SCRIPT)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)
MANIFEST = Path(__file__).parents[1] / "docs/audits/2027-v5/evidence/v5-stage-manifest.json"
PLAYBOOK_SHA = "23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c"
CORE_PASS_STATUSES = {"PASS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"}


def artifact(root, name, content=b"evidence"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {"path": name, "sha256": hashlib.sha256(content).hexdigest()}


def is_pytest_test_execution(command):
    lowered = command.lower()
    if "pytest" not in lowered:
        return False
    return not any(flag in lowered.split() for flag in ("--markers", "--collect-only", "--collectonly", "--co"))


def pytest_summary(passed, failed, skipped):
    counts = [f"{count} {name}" for name, count in (
        ("passed", passed), ("failed", failed), ("skipped", skipped),
    ) if count]
    return f"{', '.join(counts) or '0 passed'} in 0.01s"


def rewrite_command_log(root, doc, command_result, summary=None):
    log_path = root / command_result["log_path"]
    lines = [
        f"COMMAND: {command_result['command']}",
        f"CWD: {command_result['cwd']}",
        f"EXIT={command_result['exit']}",
        "SYNTHETIC TEST FIXTURE; hash-addressed log is self-attested, not authenticated",
    ]
    if summary:
        lines.append(summary)
    log_path.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256(log_path.read_bytes()).hexdigest()
    command_result["log_sha256"] = digest
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command_result["requirement_id"])
    nested["log_sha256"] = digest


def set_command_counts(doc, command_result, *, passed, failed, skipped):
    command_result.update({"passed": passed, "failed": failed, "skipped": skipped})
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command_result["requirement_id"])
    nested.update({"passed": passed, "failed": failed, "skipped_count": skipped})


def p0b_with_unrun_baseline(root, reason="Fixture baseline intentionally not run in this contract test."):
    p0a = receipt(root, "P0A")
    p = receipt(root, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"]
                   if item["requirement_id"] == "P0B.same-fixture-baseline")
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    command.update({
        "complete": False, "exit": None, "passed": None, "failed": None, "skipped": 0,
        "log_path": None, "log_sha256": None, "mandatory": False,
        "not_run_reason": reason,
    })
    nested.update({
        "complete": False, "exit_code": None, "passed": None, "failed": None,
        "skipped": False, "skipped_count": 0, "log_path": None, "log_sha256": None,
        "mandatory": False, "not_run_reason": reason,
    })
    check_id = "P0B.REGRESSION-TESTS"
    acceptance = next(item for item in doc["ledger_validation"]["acceptance_evidence"]
                      if item["id"] == check_id)
    acceptance.update({
        "status": "UNVERIFIED", "evidence": f"UNVERIFIED {check_id}: baseline not run",
        "owner": "qa", "target_stage": "P0D",
    })
    contract = next(item for item in json.loads(MANIFEST.read_text())["stages"][1]["check_contracts"]
                    if item["id"] == check_id)
    evidence_path = root / contract["evidence_path"]
    evidence = json.loads(evidence_path.read_text())
    evidence.update({"status": "UNVERIFIED", "owner": "qa", "target_stage": "P0D"})
    evidence_path.write_text(json.dumps(evidence))
    digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == contract["evidence_path"])["sha256"] = digest
    doc["ledger_validation"]["limitations"].append(
        f"UNVERIFIED {check_id}: baseline intentionally not run; target P0D."
    )
    refresh_stage_report(root, doc, "P0B")
    refresh_gates(doc, "P0B")
    p.write_text(json.dumps(doc))
    return p, doc, command, nested, acceptance, evidence_path


def receipt(root, stage, status="PASS_WITH_LIMITS", *, checks=None, deps=None, ownership=None, artifacts=None):
    contract_artifact = artifact(root, "docs/audits/UPGRADE_CONTRACT.md", b"upgrade-contract")
    stage_artifact = artifact(root, f"evidence/{stage}.txt", b"stage evidence")
    stage_spec = next(item for item in json.loads(MANIFEST.read_text())["stages"] if item["id"] == stage)
    review_decision = "PASS" if status in CORE_PASS_STATUSES else "PASS_WITH_LIMITS"
    review_doc = {"reviewer_id": "independent-reviewer", "writer_id": "implementer", "decision": review_decision,
                  "scope": "SYNTHETIC TEST FIXTURE", "findings": []}
    review_artifact = artifact(root, f"evidence/{stage}-review.json", json.dumps(review_doc).encode())
    check_artifacts = []
    support_artifacts = []
    check_status = "PASS" if status in CORE_PASS_STATUSES else "PASS_WITH_LIMITS"
    report_rows = []
    for contract in stage_spec["check_contracts"]:
        if contract["evidence_kind"] == "review":
            support_path = review_artifact["path"]
        else:
            support = artifact(root, f"evidence/{stage}/{contract['id']}.proof.json",
                               json.dumps({"check_id": contract["id"], "summary": "SYNTHETIC TEST FIXTURE specific evidence"}).encode())
            support_artifacts.append(support)
            support_path = support["path"]
        record = {
            "stage_id": stage, "check_id": contract["id"], "status": check_status,
            "evidence_kind": contract["evidence_kind"], "summary": "SYNTHETIC TEST FIXTURE check evidence",
            "command_ids": contract["required_command_ids"],
            "supporting_artifact_paths": [support_path],
        }
        check_artifacts.append(artifact(root, contract["evidence_path"], json.dumps(record).encode()))
        report_rows.append(f"| {contract['id']} | {check_status} | {contract['evidence_path']} |")
    report_body = "SYNTHETIC TEST FIXTURE stage report\n| check | status | evidence |\n" + "\n".join(report_rows)
    stage_report = artifact(root, f"docs/audits/2027-v5/{stage}.md", report_body.encode())
    tier_evidence = [{"tier": tier, "status": "PASS"} for tier in stage_spec["required_tiers"]]
    tier_evidence += [
        {"tier": tier, "status": "PASS" if status in CORE_PASS_STATUSES else "UNVERIFIED"}
        for tier in stage_spec["conditional_tiers"]
    ]
    required_gates = stage_spec["required_gates"] or ["correctness"]
    if checks is None:
        checks = [
            {"command": requirement["allowed_commands"][0], "complete": True, "exit_code": 0,
             "skipped": False, "skipped_count": 0, "mandatory": requirement["mandatory"],
             "requirement_id": requirement["id"]}
            for requirement in stage_spec["required_commands"]
        ]
    command_results = []
    required_commands = []
    for index, check in enumerate(checks):
        complete = check.get("complete") is True
        exit_code = check.get("exit_code")
        command_text = check.get("command") or ""
        is_test_suite = is_pytest_test_execution(command_text)
        inspection = "pytest" in command_text.lower() and not is_test_suite
        passed = check.get("passed", 1 if is_test_suite and exit_code == 0 else 0 if is_test_suite or inspection else None)
        failed = check.get("failed", 1 if is_test_suite and exit_code not in (None, 0) else 0)
        skipped_count = check.get("skipped_count", int(bool(check.get("skipped"))))
        cwd = next((item.get("cwd", "repo root") for item in stage_spec["required_commands"]
                    if item["id"] == check.get("requirement_id")), "repo root")
        log_lines = [
            f"COMMAND: {check.get('command')}", f"CWD: {cwd}", f"EXIT={exit_code}",
            "SYNTHETIC TEST FIXTURE; hash-addressed log is self-attested, not authenticated",
        ]
        if is_test_suite and (complete or exit_code is not None):
            log_lines.append(pytest_summary(passed or 0, failed or 0, skipped_count))
        log_text = "\n".join(log_lines) + "\n"
        log = artifact(root, f"logs/{stage}-{index}.log", log_text.encode()) if complete or exit_code is not None else None
        log_path = log["path"] if log else None
        log_sha = log["sha256"] if log else None
        check = {**check, "passed": passed, "failed": failed, "skipped_count": skipped_count,
                 "log_path": log_path, "log_sha256": log_sha}
        required_commands.append(check)
        command_results.append({
            "cwd": cwd,
            "command": check.get("command"), "level": "L1 focused test",
            "exit": exit_code, "passed": passed, "failed": failed,
            "skipped": skipped_count,
            "log_path": log_path, "log_sha256": log_sha, "complete": complete,
            "mandatory": check.get("mandatory", False), "requirement_id": check.get("requirement_id"),
        })
    payload = {
        "id": stage, "status": status, "base_sha": "0a1581153bab653d8c7257df8d6b3fd2736d8c83", "end_sha": None,
        "playbook_sha256": PLAYBOOK_SHA,
        "contract_sha256": contract_artifact["sha256"],
        "dependencies": deps or [],
        "actual_agent_assignments": [
            {"role": "test fixture", "model": "test", "effort": "low", "worktree": ".", "paths": []},
            {"role": "qa", "model": "test", "effort": "low", "worktree": ".", "paths": []},
        ],
        "changed_paths": [], "current_callsite_consumer": ["tests/test_v5_stage_ledger.py"],
        "fixture_sha256": None, "artifact_sha256": None, "effective_config_sha256": None,
        "actual_platform_provider": {"platform": "test fixture", "provider": "not_run"},
        "command_results": command_results,
        "baseline": {"status": "test fixture"}, "candidate": {"status": "test fixture"},
        "gates": [{"name": gate, "decision": review_decision if gate == "independent_review" else "PASS",
                   "evidence": "SYNTHETIC TEST FIXTURE evidence"} for gate in required_gates],
        "optional_blockers": [], "fallback": "test fixture only", "rollback": "no repository changes",
        "reviewer": {"id": "independent-reviewer", "writer": "implementer", "decision": review_decision,
                     "evidence_path": review_artifact["path"], "evidence_sha256": review_artifact["sha256"]},
        "chief_approval": "test fixture; not release approval",
        "evidence_artifacts": [contract_artifact, stage_artifact, stage_report, review_artifact, *check_artifacts, *support_artifacts, *(artifacts or [])],
        "ledger_validation": {
            "gate_evidence": [{"gate": gate, "status": review_decision if gate == "independent_review" else "PASS",
                               "evidence": "SYNTHETIC TEST FIXTURE",
                               "artifact_paths": (
                                   [stage_report["path"]] if gate == "stage_prompt_acceptance" else
                                   [item["path"] for item in [contract_artifact, stage_artifact, stage_report, review_artifact, *check_artifacts, *support_artifacts, *(artifacts or [])]] if gate == "evidence_hashes" else
                                   [review_artifact["path"]] if gate == "independent_review" else [stage_artifact["path"]]
                               ),
                               "command_ids": [item["id"] for item in stage_spec["required_commands"]] if gate == "required_checks" else [],
                               "check_ids": stage_spec["required_check_ids"] if gate == "required_checks" else []}
                              for gate in required_gates],
            "required_tiers": stage_spec["required_tiers"], "tier_evidence": tier_evidence,
            "required_commands": required_commands,
            "acceptance_evidence": [{
                "id": contract["id"], "status": check_status,
                "evidence": "SYNTHETIC TEST FIXTURE; receipt-contract test only",
                "artifact_paths": [contract["evidence_path"]],
                "command_ids": contract["required_command_ids"],
            } for contract in stage_spec["check_contracts"]],
            "reviewer": {"id": "independent-reviewer", "writer": "implementer"},
            "ownership": ownership if ownership is not None else [{"path": "src/a.py", "owner": "implementer"}],
            "blockers": [], "limitations": ["fixture leaves conditional tiers UNVERIFIED"] if status == "PASS_WITH_LIMITS" else [],
            "claims": [], "dependency_receipt_hashes": {},
        },
    }
    path = root / "receipts" / f"{stage}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def ledger(root, ids=("P0A",), statuses=None, refs=None, manifest=None):
    manifest = manifest or json.loads(MANIFEST.read_text())
    receipts = []
    for stage in ids:
        p = root / "receipts" / f"{stage}.json"
        if not p.exists():
            p = receipt(root, stage, (statuses or {}).get(stage, "PASS"))
        receipts.append({"stage_id": stage, "receipt": str(p.relative_to(root)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    next_stage = manifest["stage_order"][len(ids)] if len(ids) < len(manifest["stage_order"]) else None
    data = {
        "schema_version": 2,
        "playbook_sha256": PLAYBOOK_SHA,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "next_stage": next_stage,
        "stages": receipts,
        "deferred_worktree_paths": [],
    }
    path = root / "ledger.json"
    path.write_text(json.dumps(data))
    return path


def refresh_gates(doc, stage):
    spec = next(item for item in json.loads(MANIFEST.read_text())["stages"] if item["id"] == stage)
    meta = doc["ledger_validation"]
    by_name = {item["gate"]: item for item in meta["gate_evidence"]}
    artifacts = [item for item in doc["evidence_artifacts"] if not item.get("mutable")]
    command_ids = [item["requirement_id"] for item in doc["command_results"]
                   if item.get("requirement_id") and item.get("complete") and item.get("exit") == 0]
    for name, gate in by_name.items():
        if name == "stage_prompt_acceptance":
            gate["artifact_paths"] = [f"docs/audits/2027-v5/{stage}.md"]
            gate["command_ids"] = []
        elif name == "required_checks":
            gate["artifact_paths"] = []
            gate["command_ids"] = command_ids
            gate["check_ids"] = spec["required_check_ids"]
        elif name == "evidence_hashes":
            gate["artifact_paths"] = [item["path"] for item in artifacts]
            gate["command_ids"] = []
        elif name == "independent_review":
            gate["artifact_paths"] = [doc["reviewer"]["evidence_path"]]
            gate["command_ids"] = []
        gate["evidence"] = "SYNTHETIC TEST FIXTURE"
    doc["gates"] = [{"name": gate["gate"], "decision": gate["status"], "evidence": gate["evidence"]}
                    for gate in meta["gate_evidence"]]


def refresh_stage_report(root, doc, stage):
    report_path = root / f"docs/audits/2027-v5/{stage}.md"
    rows = [f"| {check['id']} | {check['status']} | {check['artifact_paths'][0]} |"
            for check in doc["ledger_validation"]["acceptance_evidence"]]
    report_path.write_text("SYNTHETIC TEST FIXTURE stage report\n| check | status | evidence |\n" + "\n".join(rows))
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == f"docs/audits/2027-v5/{stage}.md")["sha256"] = digest


def run(path, manifest_path=MANIFEST):
    manifest_path = Path(manifest_path)
    if manifest_path.resolve() == MANIFEST.resolve():
        return run_without_git_reconciliation(path, manifest_path)
    # Mutated manifests isolate non-pinning policy checks; production validation remains pinned.
    pinned = validator.MANIFEST_SHA256
    validator.MANIFEST_SHA256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    try:
        return run_without_git_reconciliation(path, manifest_path)
    finally:
        validator.MANIFEST_SHA256 = pinned


def run_without_git_reconciliation(path, manifest_path=MANIFEST):
    # Most receipt-contract tests use synthetic roots; the Git integration tests exercise the public fail-closed path.
    path = Path(path).resolve()
    manifest_path = Path(manifest_path).resolve()
    return validator._validate(path, manifest_path, path.parent, reconcile_git=False)


def git(root, *args):
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout.decode("utf-8").rstrip("\r\n")


def test_git_path_reconciliation_includes_dirty_and_untracked_but_omits_ignored(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Ledger test")
    git(root, "config", "user.email", "ledger-test@example.invalid")
    (root / ".gitignore").write_text(".cache/\n", encoding="utf-8")
    for name in ("staged.txt", "unstaged.txt", "deleted.txt", "rename-old.txt"):
        (root / name).write_text("base\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    base_sha = git(root, "rev-parse", "HEAD")

    (root / "staged.txt").write_text("staged edit\n", encoding="utf-8")
    git(root, "add", "staged.txt")
    (root / "unstaged.txt").write_text("unstaged edit\n", encoding="utf-8")
    (root / "deleted.txt").unlink()
    (root / "Renamed Dir").mkdir()
    git(root, "mv", "rename-old.txt", "Renamed Dir/new name.txt")
    (root / "New Dir").mkdir()
    untracked_rel = "New Dir/\u00dcber file.txt"
    (root / untracked_rel).write_text("untracked\n", encoding="utf-8")
    (root / ".cache").mkdir()
    (root / ".cache/ignored.bin").write_bytes(b"ignored")

    actual = validator._git_changed_paths(root, base_sha)
    with pytest.raises(ValueError, match="git cat-file -e"):
        validator._git_changed_paths(root, "f" * 40)
    expected_paths = (
        "staged.txt", "unstaged.txt", "deleted.txt", "rename-old.txt",
        "Renamed Dir/new name.txt", untracked_rel,
    )
    expected_keys = {validator._ownership_key(path) for path in expected_paths}
    assert expected_keys <= set(actual)
    assert validator._ownership_key(".cache/ignored.bin") not in actual

    # Receipt matching shares the validator's slash and case normalization.
    claims = ["STAGED.TXT", r"new dir\ÜBER file.txt", "deleted.txt"]
    missing = validator._unreported_git_paths(actual, claims)
    assert {validator._ownership_key(path) for path in missing} == {
        validator._ownership_key("unstaged.txt"),
        validator._ownership_key("rename-old.txt"),
        validator._ownership_key("Renamed Dir/new name.txt"),
    }


def test_git_path_reconciliation_fails_closed_without_repository_or_base(tmp_path):
    with pytest.raises(ValueError, match="rev-parse --show-toplevel failed"):
        validator._git_changed_paths(tmp_path, validator.BASE_SHA)
    receipt(tmp_path, "P0A", "PASS")
    result = validator.validate_ledger(ledger(tmp_path), root=tmp_path)
    assert not result.valid
    assert any("Git worktree path reconciliation failed" in error for error in result.errors)


def test_ledger_validator_rejects_git_changes_missing_from_receipts(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Ledger test")
    git(root, "config", "user.email", "ledger-test@example.invalid")
    (root / ".gitignore").write_text(".cache/\n", encoding="utf-8")
    (root / "baseline.txt").write_text("baseline\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    base_sha = git(root, "rev-parse", "HEAD")
    monkeypatch.setattr(validator, "BASE_SHA", base_sha)

    receipt_path = receipt(root, "P0A", "PASS")
    ledger_path = ledger(root)
    (root / ".cache").mkdir()
    (root / ".cache/ignored.bin").write_bytes(b"ignored")
    actual_paths = validator._git_changed_paths(root, base_sha)
    doc = json.loads(receipt_path.read_text())
    doc["base_sha"] = base_sha
    doc["changed_paths"] = sorted(actual_paths.values())
    doc["ledger_validation"]["ownership"] = [
        {"path": path, "owner": "test fixture"} for path in sorted(actual_paths.values())
    ]
    receipt_path.write_text(json.dumps(doc))
    data = json.loads(ledger_path.read_text())
    data["stages"][0]["sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(data))

    valid = validator.validate_ledger(ledger_path, root=root)
    assert valid.valid, valid.errors
    assert validator._ownership_key(".cache/ignored.bin") not in actual_paths

    doc["changed_paths"].remove("evidence/P0A.txt")
    receipt_path.write_text(json.dumps(doc))
    data["stages"][0]["sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(data))
    invalid = validator.validate_ledger(ledger_path, root=root)
    assert not invalid.valid
    assert invalid.next_stage == "P0A"
    assert any(
        error == "Git worktree path is missing from receipt ownership or deferred_worktree_paths: evidence/P0A.txt"
        for error in invalid.errors
    )


def test_receipt_cannot_claim_unchanged_or_nonexistent_git_paths(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Ledger test")
    git(root, "config", "user.email", "ledger-test@example.invalid")
    (root / "unchanged.txt").write_text("baseline\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    base_sha = git(root, "rev-parse", "HEAD")
    monkeypatch.setattr(validator, "BASE_SHA", base_sha)

    (root / "changed.txt").write_text("actual change\n", encoding="utf-8")
    receipt_path = receipt(root, "P0A", "PASS")
    ledger_path = ledger(root)
    actual_paths = validator._git_changed_paths(root, base_sha)

    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    doc["base_sha"] = base_sha
    doc["changed_paths"] = sorted(actual_paths.values()) + [
        "unchanged.txt",
        "never-existed.txt",
    ]
    doc["ledger_validation"]["ownership"] = [
        {"path": path, "owner": "test fixture"} for path in doc["changed_paths"]
    ]
    receipt_path.write_text(json.dumps(doc), encoding="utf-8")

    ledger_doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_doc["stages"][0]["sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(ledger_doc), encoding="utf-8")

    result = validator.validate_ledger(ledger_path, root=root)

    assert not result.valid
    assert any("changed_paths" in error and "unchanged.txt" in error for error in result.errors)
    assert any("changed_paths" in error and "never-existed.txt" in error for error in result.errors)


def test_invalid_ledger_schema_does_not_advance_next_stage(tmp_path):
    ledger_path = ledger(tmp_path)
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    data["schema_version"] = 3
    ledger_path.write_text(json.dumps(data), encoding="utf-8")

    result = run_without_git_reconciliation(ledger_path)

    assert not result.valid
    assert result.next_stage == "P0A"
    assert "ledger schema_version must be 1 or 2" in result.errors


def test_malformed_manifest_stage_id_keeps_first_stage_as_next_stage(tmp_path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["stages"][1]["id"] = []
    manifest_path = tmp_path / "malformed-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    ledger_path = ledger(tmp_path)
    ledger_doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_doc["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(ledger_doc), encoding="utf-8")

    result = validator.validate_ledger(
        ledger_path, manifest_path=manifest_path, root=tmp_path,
    )

    assert not result.valid
    assert result.next_stage == "P0A"
    assert any("malformed ledger or manifest structure" in error for error in result.errors)


def test_deferred_paths_hash_bind_added_modified_and_deleted_worktree_state(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Ledger test")
    git(root, "config", "user.email", "ledger-test@example.invalid")
    (root / "baseline.txt").write_text("baseline\n", encoding="utf-8")
    (root / "tracked.txt").write_text("base content\n", encoding="utf-8")
    (root / "deleted.txt").write_text("delete me\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    base_sha = git(root, "rev-parse", "HEAD")
    monkeypatch.setattr(validator, "BASE_SHA", base_sha)

    (root / "future").mkdir()
    (root / "future/new.txt").write_text("new candidate\n", encoding="utf-8")
    (root / "tracked.txt").write_text("changed content\n", encoding="utf-8")
    (root / "deleted.txt").unlink()

    receipt_path = receipt(root, "P0A", "PASS")
    ledger_path = ledger(root)
    actual_paths = validator._git_changed_paths(root, base_sha)
    deferred_names = {"future/new.txt", "tracked.txt", "deleted.txt"}
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    doc["base_sha"] = base_sha
    doc["changed_paths"] = [path for path in actual_paths.values() if path not in deferred_names]
    doc["ledger_validation"]["ownership"] = [
        {"path": path, "owner": "test fixture"} for path in doc["changed_paths"]
    ]
    receipt_path.write_text(json.dumps(doc), encoding="utf-8")

    ledger_doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_doc["deferred_worktree_paths"] = []
    for path in sorted(deferred_names):
        ledger_doc["deferred_worktree_paths"].append({
            "path": path,
            "owner_stage": "P0B",
            "owner_role": "P0B evidence package refresh",
            "reason": "Synthetic future-stage ownership test; this record is not stage acceptance evidence.",
            "disposition": "DEFERRED_NOT_ACCEPTED",
            "base_state": validator._git_blob_state(root, base_sha, path),
            "worktree_state": validator._worktree_path_state(root, path),
        })
    ledger_doc["stages"][0]["sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(ledger_doc), encoding="utf-8")

    result = validator.validate_ledger(ledger_path, root=root)
    assert result.valid, result.errors
    assert result.next_stage == "P0B"


def test_deferred_paths_reject_stale_hashes_duplicates_overlap_and_past_owners(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Ledger test")
    git(root, "config", "user.email", "ledger-test@example.invalid")
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    (root / "pending.txt").write_text("pending\n", encoding="utf-8")
    actual = {validator._ownership_key("pending.txt"): "pending.txt"}
    base_sha = git(root, "rev-parse", "HEAD")
    record = {
        "path": "pending.txt",
        "owner_stage": "P0B",
        "owner_role": "qa",
        "reason": "Pending test record.",
        "disposition": "DEFERRED_NOT_ACCEPTED",
        "base_state": None,
        "worktree_state": validator._worktree_path_state(root, "pending.txt"),
    }
    order = json.loads(MANIFEST.read_text(encoding="utf-8"))["stage_order"]

    errors, paths = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [record]}, root, order, 1, [], actual, base_sha,
    )
    assert not errors
    assert paths == {validator._ownership_key("pending.txt")}

    changed = dict(record, worktree_state={"kind": "file", "mode": "100644", "sha256": "0" * 64})
    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [changed]}, root, order, 1, [], actual, base_sha,
    )
    assert any("worktree state mismatch" in error for error in errors)

    duplicate = dict(record, path="./PENDING.TXT")
    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [record, duplicate]}, root, order, 1, [], actual, base_sha,
    )
    assert any("duplicate deferred worktree path" in error for error in errors)

    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [record]}, root, order, 1, ["pending.txt"], actual, base_sha,
    )
    assert any("also owned by a stage receipt" in error for error in errors)

    prior = dict(record, owner_stage="P0A")
    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [prior]}, root, order, 1, [], actual, base_sha,
    )
    assert any("already in the accepted prefix" in error for error in errors)

    unknown = dict(record, owner_stage="P2G")
    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [unknown]}, root, order, 1, [], actual, base_sha,
    )
    assert any("unknown owner stage" in error for error in errors)

    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [record]}, root, order, 2, [], actual, base_sha,
    )
    assert any("already in the accepted prefix" in error for error in errors)

    (root / "pending.txt").unlink()
    errors, _ = validator._validate_deferred_worktree_paths(
        {"deferred_worktree_paths": [record]}, root, order, 1, [], {}, base_sha,
    )
    assert any("not present in the live Git change set" in error for error in errors)


def test_ledger_schema_requires_explicit_v2_deferred_path_contract():
    schema = json.loads((MANIFEST.parent / "v5-stage-ledger.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == 2
    assert "deferred_worktree_paths" in schema["required"]
    record = schema["$defs"]["deferredWorktreePath"]
    assert set(record["required"]) == {
        "path", "owner_stage", "owner_role", "reason", "disposition", "base_state", "worktree_state",
    }
    assert record["properties"]["disposition"]["const"] == "DEFERRED_NOT_ACCEPTED"


def test_valid_prefix_and_progression_only_limits(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["limitations"] = ["Hardware evidence remains UNVERIFIED"]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path, statuses={"P0A": "PASS_WITH_LIMITS"})
    result = run(lp)
    assert result.valid, result.errors
    assert result.next_stage == "P0B"


def test_pass_core_with_optional_blockers_requires_disabled_reasoned_blockers(tmp_path):
    status = "PASS_CORE_WITH_OPTIONAL_BLOCKERS"
    p = receipt(tmp_path, "P0A", status)
    doc = json.loads(p.read_text())
    doc["optional_blockers"] = [{"enabled": False, "reason": "Optional geometry remains disabled."}]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, statuses={"P0A": status}))
    assert result.valid, result.errors
    assert result.next_stage == "P0B"

    for blockers in (
        [],
        [{"enabled": True, "reason": "Capability still enabled."}],
        [{"enabled": False, "reason": "   "}],
        [{"reason": "Missing enabled state."}],
        [None],
        ["not an object"],
    ):
        p = receipt(tmp_path, "P0A", status)
        doc = json.loads(p.read_text())
        doc["optional_blockers"] = blockers
        p.write_text(json.dumps(doc))
        result = run(ledger(tmp_path, statuses={"P0A": status}))
        assert not result.valid
        assert any("optional blocker" in error.lower() for error in result.errors)


@pytest.mark.parametrize("blockers", ["not a list", {"enabled": False, "reason": "wrong container"}, None])
def test_optional_blockers_must_be_a_list(tmp_path, blockers):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["optional_blockers"] = blockers
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert result.next_stage == "P0A"
    assert any("optional_blockers must be a list" in error for error in result.errors)


def test_pass_cannot_claim_optional_blockers(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["optional_blockers"] = [{"enabled": False, "reason": "Optional geometry is disabled."}]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("PASS cannot include optional blockers" in error for error in result.errors)


def test_completed_command_requires_a_hash_addressed_log(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["log_path"] = None
    doc["command_results"][0]["log_sha256"] = None
    doc["ledger_validation"]["required_commands"][0]["log_path"] = None
    doc["ledger_validation"]["required_commands"][0]["log_sha256"] = None
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("hash-addressed log" in error for error in result.errors)

    p = receipt(tmp_path, "P0A", checks=[{
        "command": "pytest failed without retained output", "complete": False,
        "exit_code": 1, "skipped": False, "mandatory": False,
    }])
    doc = json.loads(p.read_text())
    doc["command_results"][0]["log_path"] = None
    doc["command_results"][0]["log_sha256"] = None
    doc["ledger_validation"]["required_commands"][0]["log_path"] = None
    doc["ledger_validation"]["required_commands"][0]["log_sha256"] = None
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("hash-addressed log" in error for error in result.errors)


def test_partial_or_wrong_command_log_is_rejected(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["log_sha256"] = None
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid

    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["log_sha256"] = "0" * 64
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_command_log_header_must_match_receipt_command_cwd_and_exit(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    command = doc["command_results"][0]
    log_path = tmp_path / command["log_path"]
    log_path.write_text("COMMAND: different command\nCWD: repo root\nEXIT=0\nforged output\n")
    digest = hashlib.sha256(log_path.read_bytes()).hexdigest()
    command["log_sha256"] = digest
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    nested["log_sha256"] = digest
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("command log header differs" in error for error in result.errors)


def test_zero_exit_command_with_reported_failures_is_not_successful(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    command = doc["command_results"][0]
    command["failed"] = 1
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    nested["failed"] = 1
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("failure count must be non-negative and zero for exit 0" in error for error in result.errors)


def test_nonzero_exit_non_test_command_can_report_zero_failed(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0A.submodules")
    command["exit"] = 1
    command["failed"] = 0
    rewrite_command_log(tmp_path, doc, command)
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    nested["exit_code"] = 1
    nested["failed"] = 0
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    assert run(ledger(tmp_path)).valid


def test_self_attested_pytest_summary_counts_match_receipt(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    assert is_pytest_test_execution(command["command"])
    assert run(ledger(tmp_path, ids=("P0A", "P0B"))).valid

    command["passed"] = 2
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    nested["passed"] = 2
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("pytest summary counts differ" in error for error in result.errors)


def test_self_attested_successful_pytest_suite_requires_a_summary(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    rewrite_command_log(tmp_path, doc, command)
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("no parseable summary" in error for error in result.errors)


def test_self_attested_pytest_summary_compares_pass_fail_and_skip_counts(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    for field, top_value, nested_field in (("passed", 2, "passed"), ("failed", 1, "failed"), ("skipped", 1, "skipped_count")):
        command[field] = top_value
        nested[nested_field] = top_value
        p.write_text(json.dumps(doc))
        result = run(ledger(tmp_path, ids=("P0A", "P0B")))
        assert not result.valid
        assert any("pytest summary counts differ" in error for error in result.errors)
        command[field] = 1 if field == "passed" else 0
        nested[nested_field] = 1 if field == "passed" else 0


def test_self_attested_all_skipped_pytest_summary_does_not_count_as_success(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    set_command_counts(doc, command, passed=0, failed=0, skipped=3)
    rewrite_command_log(tmp_path, doc, command, "3 skipped in 0.01s")
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("no passing tests" in error for error in result.errors)


def test_self_attested_xfail_outcomes_are_unmodeled_and_require_limited_evidence(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    set_command_counts(doc, command, passed=1, failed=0, skipped=0)
    rewrite_command_log(tmp_path, doc, command, "1 passed, 2 xfailed, 1 xpassed in 0.01s")
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("unmodeled pytest outcomes require PASS_WITH_LIMITS" in error for error in result.errors)

    doc["ledger_validation"]["limitations"].append(
        "Unmodeled pytest outcomes: xfailed=2, xpassed=1; counts are not represented by receipt fields."
    )
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert result.valid, result.errors


def test_self_attested_xpassed_outcome_is_not_counted_as_a_passing_test(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-tests")
    set_command_counts(doc, command, passed=0, failed=0, skipped=0)
    rewrite_command_log(tmp_path, doc, command, "1 xpassed in 0.01s")
    doc["ledger_validation"]["limitations"].append(
        "Unmodeled pytest outcomes: xpassed=1; counts are not represented by receipt fields."
    )
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("no passing tests" in error for error in result.errors)


def test_self_attested_pytest_inspection_commands_need_no_test_summary(tmp_path):
    p0a = receipt(tmp_path, "P0A")
    p = receipt(tmp_path, "P0B", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    doc = json.loads(p.read_text())
    for requirement_id in ("P0B.pytest-markers", "P0B.app-collection"):
        command = next(item for item in doc["command_results"] if item["requirement_id"] == requirement_id)
        assert not is_pytest_test_execution(command["command"])
        set_command_counts(doc, command, passed=0, failed=0, skipped=0)
        rewrite_command_log(tmp_path, doc, command)
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert result.valid, result.errors


def test_self_attested_optional_not_run_command_supports_only_unverified_check(tmp_path):
    p, doc, command, nested, acceptance, _ = p0b_with_unrun_baseline(tmp_path)
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert result.valid, result.errors

    contract = next(item for item in json.loads(MANIFEST.read_text())["stages"][1]["check_contracts"]
                    if item["id"] == acceptance["id"])
    evidence_path = tmp_path / contract["evidence_path"]
    evidence = json.loads(evidence_path.read_text())
    for status in ("PASS", "PASS_WITH_LIMITS"):
        acceptance["status"] = status
        evidence["status"] = status
        evidence_path.write_text(json.dumps(evidence))
        digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        next(item for item in doc["evidence_artifacts"] if item["path"] == contract["evidence_path"])["sha256"] = digest
        refresh_stage_report(tmp_path, doc, "P0B")
        refresh_gates(doc, "P0B")
        p.write_text(json.dumps(doc))
        result = run(ledger(tmp_path, ids=("P0A", "P0B")))
        assert not result.valid
        assert any("NOT_RUN command may support only an UNVERIFIED acceptance check" in error
                   for error in result.errors)


def test_self_attested_not_run_command_requires_matching_reason_and_optional_manifest_id(tmp_path):
    p, doc, command, nested, _, _ = p0b_with_unrun_baseline(tmp_path)
    command["not_run_reason"] = "Not run by agreement."
    nested.pop("not_run_reason", None)
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("NOT_RUN command requires matching nonempty reasons" in error for error in result.errors)

    p, doc, command, nested, _, _ = p0b_with_unrun_baseline(tmp_path)
    command["not_run_reason"] = "Not run by agreement."
    nested["not_run_reason"] = "Different nested reason."
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("NOT_RUN command requires matching nonempty reasons" in error for error in result.errors)

    p, doc, command, nested, _, _ = p0b_with_unrun_baseline(tmp_path)
    command = next(item for item in doc["command_results"] if item["requirement_id"] == "P0B.cleanup-help")
    nested = next(item for item in doc["ledger_validation"]["required_commands"]
                  if item["requirement_id"] == command["requirement_id"])
    command.update({
        "complete": False, "exit": None, "passed": None, "failed": None, "skipped": 0,
        "log_path": None, "log_sha256": None, "not_run_reason": "Mandatory command not run.",
    })
    nested.update({
        "complete": False, "exit_code": None, "passed": None, "failed": None,
        "skipped": False, "skipped_count": 0, "log_path": None, "log_sha256": None,
        "not_run_reason": "Mandatory command not run.",
    })
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path, ids=("P0A", "P0B")))
    assert not result.valid
    assert any("NOT_RUN is permitted only for manifest-optional commands" in error
               for error in result.errors)


def test_acceptance_support_artifact_cannot_be_reused_across_checks(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    contracts = next(item for item in json.loads(MANIFEST.read_text())["stages"] if item["id"] == "P0A")["check_contracts"]
    first_record = json.loads((tmp_path / contracts[0]["evidence_path"]).read_text())
    second_path = tmp_path / contracts[1]["evidence_path"]
    second_record = json.loads(second_path.read_text())
    second_record["supporting_artifact_paths"] = first_record["supporting_artifact_paths"]
    second_path.write_text(json.dumps(second_record))
    digest = hashlib.sha256(second_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == contracts[1]["evidence_path"])["sha256"] = digest
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("reused by unrelated checks" in error for error in result.errors)


def test_stage_report_requires_exact_check_table_rows(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    report_path = tmp_path / "docs/audits/2027-v5/P0A.md"
    report = report_path.read_text()
    check = doc["ledger_validation"]["acceptance_evidence"][0]
    row = f"| {check['id']} | {check['status']} | {check['artifact_paths'][0]} |"
    report_path.write_text(report.replace(row, f"| prefix-{check['id']} | {check['status']} | {check['artifact_paths'][0]} |", 1))
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == "docs/audits/2027-v5/P0A.md")["sha256"] = digest
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("stage report must show each check result" in error for error in result.errors)


def test_missing_playbook_receipt_field_is_rejected(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    del doc["candidate"]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_manifest_has_exact_42_stage_order_and_dependencies():
    manifest = json.loads(MANIFEST.read_text())
    expected = "P0A P0B P0C P0D P1A P1B P1C P1D P1E P1F P1G P2A P2B P2C P2D P3A P3B P3C P4A P4B P4C P5A P5B P5C P5D P5E P5F P6A P6B P6C P6D P7A P7B P7C P7D P8A P8B P8C P8D P8E P8F P8G".split()
    assert [s["id"] for s in manifest["stages"]] == expected
    assert len(expected) == 42


def test_weakened_manifest_is_rejected_even_when_ledger_hash_matches(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["stages"][0]["required_gates"] = []
    mp = tmp_path / "weakened-manifest.json"
    mp.write_text(json.dumps(manifest))
    lp = ledger(tmp_path, manifest=manifest)
    result = run_without_git_reconciliation(lp, mp)
    assert not result.valid
    assert any("pinned reviewed manifest" in error for error in result.errors)


def test_manifest_override_cannot_bypass_production_pin(tmp_path):
    weakened = json.loads(MANIFEST.read_text())
    weakened["stages"][0]["required_check_ids"] = []
    mp = tmp_path / "override.json"
    mp.write_text(json.dumps(weakened))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text())
    data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    lp.write_text(json.dumps(data))
    result = run_without_git_reconciliation(lp, mp)
    assert not result.valid
    assert any("pinned reviewed manifest" in error for error in result.errors)


def test_contract_path_alias_cannot_masquerade_as_stage_evidence(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    contract = next(item for item in doc["evidence_artifacts"] if item["path"] == "docs/audits/UPGRADE_CONTRACT.md")
    doc["evidence_artifacts"] = [{**contract, "path": "./docs/audits/UPGRADE_CONTRACT.md"}]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("stage-specific evidence artifact" in error for error in result.errors)


def test_command_mandatory_cannot_be_downgraded_and_counts_must_match(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    index = next(i for i, item in enumerate(doc["command_results"]) if item["requirement_id"] == "P0A.git-head")
    doc["command_results"][index]["mandatory"] = False
    doc["ledger_validation"]["required_commands"][index]["mandatory"] = False
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("mandatory flag differs from manifest" in error for error in result.errors)

    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["skipped"] = 3
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("skipped count differs" in error for error in result.errors)


def test_changed_path_must_be_owned_or_assigned(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["changed_paths"] = ["app/secretly-changed.py"]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("changed path is missing" in error for error in result.errors)


def test_acceptance_ids_and_gate_artifact_links_are_complete(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["acceptance_evidence"].pop()
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid

    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    stage_gate = next(item for item in doc["ledger_validation"]["gate_evidence"] if item["gate"] == "stage_prompt_acceptance")
    stage_gate["artifact_paths"] = ["./docs/audits/UPGRADE_CONTRACT.md"]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("stage_prompt_acceptance must link its stage report" in error for error in result.errors)

    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    hash_gate = next(item for item in doc["ledger_validation"]["gate_evidence"] if item["gate"] == "evidence_hashes")
    hash_gate["artifact_paths"].pop()
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("reference every declared evidence artifact" in error for error in result.errors)


def test_acceptance_check_cannot_reuse_another_checks_artifact(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    first, second = doc["ledger_validation"]["acceptance_evidence"][:2]
    first["artifact_paths"] = second["artifact_paths"]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("canonical evidence artifact" in error for error in result.errors)


def test_acceptance_artifact_content_must_bind_the_check_id(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    check = doc["ledger_validation"]["acceptance_evidence"][0]
    check_path = tmp_path / check["artifact_paths"][0]
    record = json.loads(check_path.read_text())
    record["check_id"] = "P0A.UNRELATED-CHECK"
    check_path.write_text(json.dumps(record))
    digest = hashlib.sha256(check_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == check["artifact_paths"][0])["sha256"] = digest
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("typed check contract" in error for error in result.errors)


def test_independent_review_record_is_bound_to_review_identity_and_decision(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    review = doc["reviewer"]
    path = tmp_path / review["evidence_path"]
    record = json.loads(path.read_text())
    record["decision"] = "FAIL"
    path.write_text(json.dumps(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    review["evidence_sha256"] = digest
    next(item for item in doc["evidence_artifacts"] if item["path"] == review["evidence_path"])["sha256"] = digest
    doc["ledger_validation"]["gate_evidence"][-1]["artifact_paths"] = [review["evidence_path"]]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("independent review artifact does not match" in error for error in result.errors)


def test_self_attested_blocked_review_is_bound_and_never_advances(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    review = doc["reviewer"]
    path = tmp_path / review["evidence_path"]
    record = json.loads(path.read_text())
    record.update({
        "decision": "FAIL",
        "findings": [{"status": "blocked", "summary": "review found required evidence missing"}],
    })
    path.write_text(json.dumps(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    review.update({"decision": "FAIL", "evidence_sha256": digest})
    next(item for item in doc["evidence_artifacts"] if item["path"] == review["evidence_path"])["sha256"] = digest

    for gate_name in ("independent_review", "required_checks"):
        gate = next(item for item in doc["ledger_validation"]["gate_evidence"]
                    if item["gate"] == gate_name)
        gate["status"] = "FAIL"
    review_check = next(item for item in doc["ledger_validation"]["acceptance_evidence"]
                        if item["id"] == "P0A.INDEPENDENT-REVIEW")
    review_check["status"] = "FAIL"
    check_path = tmp_path / review_check["artifact_paths"][0]
    check_record = json.loads(check_path.read_text())
    check_record["status"] = "FAIL"
    check_path.write_text(json.dumps(check_record))
    check_digest = hashlib.sha256(check_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == review_check["artifact_paths"][0])["sha256"] = check_digest
    refresh_stage_report(tmp_path, doc, "P0A")
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))

    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("failed gate blocks progression" in error for error in result.errors)
    assert any("required acceptance check is not verified: P0A.INDEPENDENT-REVIEW" in error
               for error in result.errors)
    assert not any("independent review artifact SHA mismatch" in error for error in result.errors)
    assert not any("independent review artifact does not match" in error for error in result.errors)

    review_gate = next(item for item in doc["ledger_validation"]["gate_evidence"]
                       if item["gate"] == "independent_review")
    review_gate["status"] = "PASS"
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert any("independent-review gate differs from review record decision" in error
               for error in result.errors)

    review_gate["status"] = "FAIL"
    review_check["status"] = "PASS"
    check_record["status"] = "PASS"
    check_path.write_text(json.dumps(check_record))
    check_digest = hashlib.sha256(check_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == review_check["artifact_paths"][0])["sha256"] = check_digest
    refresh_stage_report(tmp_path, doc, "P0A")
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert any("independent-review acceptance check differs from review record decision" in error
               for error in result.errors)


def test_review_schema_supports_failed_blocked_reviews_without_weakening_passes():
    schema_path = Path(__file__).parents[1] / "docs/audits/2027-v5/evidence/v5-stage-ledger.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    review = schema["$defs"]["independentReview"]
    finding = schema["$defs"]["independentReviewFinding"]

    assert review["properties"]["decision"]["enum"] == ["PASS", "PASS_WITH_LIMITS", "FAIL"]
    assert finding["properties"]["status"]["enum"] == ["resolved", "carried_forward", "blocked"]
    assert schema["$defs"]["receipt"]["properties"]["reviewer"]["properties"]["decision"]["enum"] == [
        "PASS", "PASS_WITH_LIMITS", "FAIL",
    ]

    rules = review["allOf"]
    fail_rule = next(rule for rule in rules if rule["if"]["properties"]["decision"].get("const") == "FAIL")
    fail_findings = fail_rule["then"]["properties"]["findings"]
    assert fail_findings["minContains"] == 1
    assert fail_findings["contains"]["properties"]["status"]["const"] == "blocked"

    non_fail_rule = next(rule for rule in rules if "not" in rule["if"]["properties"]["decision"])
    non_fail_finding_rule = non_fail_rule["then"]["properties"]["findings"]["items"]["not"]
    assert non_fail_finding_rule["properties"]["status"]["const"] == "blocked"


def test_optional_blocker_schema_requires_disabled_reason_for_core_pass():
    schema_path = Path(__file__).parents[1] / "docs/audits/2027-v5/evidence/v5-stage-ledger.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    receipt_schema = schema["$defs"]["receipt"]
    assert "PASS_CORE_WITH_OPTIONAL_BLOCKERS" in receipt_schema["properties"]["status"]["enum"]
    blocker = schema["$defs"]["optionalBlocker"]
    assert blocker["required"] == ["enabled", "reason"]
    assert blocker["properties"]["enabled"]["const"] is False
    assert blocker["properties"]["reason"]["pattern"] == "\\S"

    core_rule = next(
        rule for rule in receipt_schema["allOf"]
        if rule["if"]["properties"]["status"].get("const") == "PASS_CORE_WITH_OPTIONAL_BLOCKERS"
    )
    blockers = core_rule["then"]["properties"]["optional_blockers"]
    assert blockers["minItems"] == 1
    pass_rule = next(
        rule for rule in receipt_schema["allOf"]
        if rule["if"]["properties"]["status"].get("const") == "PASS"
    )
    assert pass_rule["then"]["properties"]["optional_blockers"]["maxItems"] == 0


def test_independent_review_cannot_pass_with_carried_findings(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    review = doc["reviewer"]
    path = tmp_path / review["evidence_path"]
    record = json.loads(path.read_text())
    record["findings"] = [{"status": "carried_forward", "summary": "unresolved blocker", "owner": "qa", "target_stage": "P0B"}]
    path.write_text(json.dumps(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    review["evidence_sha256"] = digest
    next(item for item in doc["evidence_artifacts"] if item["path"] == review["evidence_path"])["sha256"] = digest
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("PASS review cannot carry unresolved findings" in error for error in result.errors)


def test_limited_review_carry_forward_requires_assigned_owner_and_later_target(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    review = doc["reviewer"]
    path = tmp_path / review["evidence_path"]
    record = json.loads(path.read_text())
    summary = "carry forward an open evidence issue"
    record.update({"decision": "PASS_WITH_LIMITS", "findings": [{
        "status": "carried_forward", "summary": summary, "owner": "qa", "target_stage": "P0B",
    }]})
    path.write_text(json.dumps(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    review.update({"decision": "PASS_WITH_LIMITS", "evidence_sha256": digest})
    next(item for item in doc["evidence_artifacts"] if item["path"] == review["evidence_path"])["sha256"] = digest
    doc["ledger_validation"]["limitations"].append(summary)
    next(item for item in doc["ledger_validation"]["gate_evidence"] if item["gate"] == "independent_review")["status"] = "PASS_WITH_LIMITS"
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    assert run(ledger(tmp_path)).valid

    for owner, target in (("unassigned role", "P0B"), ("qa", "P0A")):
        record["findings"][0].update({"owner": owner, "target_stage": target})
        path.write_text(json.dumps(record))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        review["evidence_sha256"] = digest
        next(item for item in doc["evidence_artifacts"] if item["path"] == review["evidence_path"])["sha256"] = digest
        p.write_text(json.dumps(doc))
        result = run(ledger(tmp_path))
        assert not result.valid
        assert any("carried review finding requires matching limitation, owner, and target stage" in error
                   for error in result.errors)


def test_unverified_acceptance_check_requires_manifest_allowance_and_carry_forward(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    contract = manifest["stages"][0]["check_contracts"][0]
    contract["allow_unverified"] = True
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    check = next(item for item in doc["ledger_validation"]["acceptance_evidence"] if item["id"] == contract["id"])
    check["status"] = "UNVERIFIED"
    check["evidence"] = f"UNVERIFIED {contract['id']}: deferred evidence"
    check["owner"] = "qa"
    check["target_stage"] = "P0D"
    evidence_path = tmp_path / contract["evidence_path"]
    evidence_record = json.loads(evidence_path.read_text())
    evidence_record.update({"status": "UNVERIFIED", "owner": "qa", "target_stage": "P0D"})
    evidence_path.write_text(json.dumps(evidence_record))
    digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    next(item for item in doc["evidence_artifacts"] if item["path"] == contract["evidence_path"])["sha256"] = digest
    doc["ledger_validation"]["limitations"].append(f"UNVERIFIED {contract['id']}: deferred evidence to P0D")
    refresh_stage_report(tmp_path, doc, "P0A")
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    ledger_path = ledger(tmp_path)
    ledger_doc = json.loads(ledger_path.read_text())
    ledger_doc["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ledger_path.write_text(json.dumps(ledger_doc))
    result = run(ledger_path, manifest_path)
    assert result.valid, result.errors


def test_unverified_check_owner_must_be_assigned_and_target_must_be_later(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    contract = manifest["stages"][0]["check_contracts"][0]
    contract["allow_unverified"] = True
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    check = next(item for item in doc["ledger_validation"]["acceptance_evidence"] if item["id"] == contract["id"])
    check.update({"status": "UNVERIFIED", "evidence": f"UNVERIFIED {contract['id']}: deferred evidence",
                  "owner": "qa", "target_stage": "P0D"})
    evidence_path = tmp_path / contract["evidence_path"]
    evidence_record = json.loads(evidence_path.read_text())
    evidence_record.update({"status": "UNVERIFIED", "owner": "qa", "target_stage": "P0D"})
    evidence_path.write_text(json.dumps(evidence_record))
    doc["ledger_validation"]["limitations"].append(f"UNVERIFIED {contract['id']}: deferred evidence to P0D")
    refresh_stage_report(tmp_path, doc, "P0A")
    refresh_gates(doc, "P0A")

    for owner, target, expected_error in (("unassigned role", "P0D", "assigned owner"), ("qa", "P0A", "later target stage")):
        check.update({"owner": owner, "target_stage": target})
        evidence_record.update({"owner": owner, "target_stage": target})
        evidence_path.write_text(json.dumps(evidence_record))
        digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        next(item for item in doc["evidence_artifacts"] if item["path"] == contract["evidence_path"])["sha256"] = digest
        p.write_text(json.dumps(doc))
        ledger_path = ledger(tmp_path)
        ledger_doc = json.loads(ledger_path.read_text())
        ledger_doc["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        ledger_path.write_text(json.dumps(ledger_doc))
        result = run(ledger_path, manifest_path)
        assert not result.valid
        assert any(expected_error in error for error in result.errors), result.errors


def test_missing_stage_gap_and_reordering_fail(tmp_path):
    for ids in (("P0A", "P0C"), ("P0B", "P0A")):
        result = run(ledger(tmp_path, ids=ids))
        assert not result.valid


def test_wrong_receipt_sha_fails(tmp_path):
    p = ledger(tmp_path)
    data = json.loads(p.read_text())
    data["stages"][0]["sha256"] = "0" * 64
    p.write_text(json.dumps(data))
    assert not run(p).valid


def test_stale_dependency_fails(tmp_path):
    a = receipt(tmp_path, "P0A")
    b = receipt(tmp_path, "P0B", deps=[{"id": "P0A", "receipt_sha256": "0" * 64}])
    lp = tmp_path / "ledger.json"
    lp.write_text(json.dumps({"playbook_sha256": PLAYBOOK_SHA, "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), "next_stage": "P0C", "stages": [
        {"stage_id": "P0A", "receipt": str(a.relative_to(tmp_path)), "sha256": hashlib.sha256(a.read_bytes()).hexdigest()},
        {"stage_id": "P0B", "receipt": str(b.relative_to(tmp_path)), "sha256": hashlib.sha256(b.read_bytes()).hexdigest()}]}))
    assert not run(lp).valid


def test_incomplete_and_skipped_required_commands_fail(tmp_path):
    for cmd in ([{"command": "pytest", "complete": False, "exit_code": None, "skipped": False}],
                [{"command": "pytest", "complete": True, "exit_code": 0, "skipped": True, "mandatory": True}]):
        p = receipt(tmp_path, "P0A", checks=cmd)
        lp = ledger(tmp_path)
        assert not run(lp).valid


def test_conflicting_ownership_fails_but_shared_is_allowed(tmp_path):
    p = receipt(tmp_path, "P0A", ownership=[{"path": "src/a.py", "owner": "one"}, {"path": "src/a.py", "owner": "two"}])
    assert not run(ledger(tmp_path)).valid
    p = receipt(tmp_path, "P0A", ownership=[{"path": "src/a.py", "owner": "one"}, {"path": "src/a.py", "owner": "two", "shared": True}])
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["shared_paths"] = ["src/a.py"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert run(lp, mp).valid


def test_mocked_l3_and_missing_rights_evidence_fail(tmp_path):
    for claims in ([{"level": "L3", "origin": "mock"}], [{"level": "L3", "origin": "runtime", "artifacts": [{"kind": "model", "path": "m.bin"}]}]):
        p = receipt(tmp_path, "P0A", "PASS")
        doc = json.loads(p.read_text()); doc["ledger_validation"]["claims"] = claims; p.write_text(json.dumps(doc))
        assert not run(ledger(tmp_path)).valid


def test_false_pass_with_blockers_or_unverified_gate_fails(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text()); doc["ledger_validation"]["blockers"] = ["open issue"]; p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text()); doc["ledger_validation"]["gate_evidence"] = [{"gate": "mandatory", "status": "UNVERIFIED"}]; p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_blockers_limitations_and_changed_paths_reject_malformed_container_types(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["blockers"] = "hidden unresolved blocker"
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("blockers must be a list" in error for error in result.errors)

    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["limitations"] = "hidden limitation"
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("limitations must be a list" in error for error in result.errors)

    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["changed_paths"] = "app/changed.py"
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("changed_paths must be a list" in error for error in result.errors)

    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["claims"] = "hidden L5 claim"
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert any("claims must be a list" in error for error in result.errors)


def test_gate_condition_flags_must_be_booleans(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["gate_evidence"].append({
        "gate": "optional_runtime", "status": "UNVERIFIED", "external": "false", "required": False,
    })
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_manifest_required_gate_cannot_be_downgraded(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    for gate in doc["ledger_validation"]["gate_evidence"]:
        if gate["gate"] == "independent_review":
            gate.update({"status": "UNVERIFIED", "required": False, "conditional": True, "external": True})
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_evidence_traversal_and_symlink_fail(tmp_path):
    p = receipt(tmp_path, "P0A", artifacts=[{"path": "../outside", "sha256": "0" * 64}])
    assert not run(ledger(tmp_path)).valid
    outside = tmp_path / "outside"; outside.write_text("x")

    try:
        link = tmp_path / "linked"
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation unavailable on this Windows host")
    p = receipt(tmp_path, "P0A", artifacts=[{"path": "linked", "sha256": hashlib.sha256(b"x").hexdigest()}])
    assert not run(ledger(tmp_path)).valid


def test_dependency_tier_manifest_contract():
    manifest = json.loads(MANIFEST.read_text())
    by_id = {x["id"]: x for x in manifest["stages"]}
    assert by_id["P1F"]["depends_on"] == ["P1E", "P1B", "P1C"]
    assert set(by_id["P1D"]["depends_on"]) == {"P1C", "P1A", "P1B", "P0C"}
    assert set(by_id["P6A"]["depends_on"]) == {"P5F", "P1D", "P5A"}
    assert set(by_id["P0C"]["depends_on"]) == {"P0A", "P0B"}
    assert set(by_id["P0D"]["depends_on"]) == {"P0A", "P0B", "P0C"}
    assert set(by_id["P8G"]["depends_on"]) == set(manifest["stage_order"][:-1])
    assert by_id["P4C"]["conditional_tiers"] == ["L3", "L4"]
    assert all(stage["required_gates"] and stage["shared_paths"] for stage in manifest["stages"])
    for stage_id, tiers in {
        "P1D": {"L3"}, "P1E": {"L3"}, "P1G": {"L3"}, "P4B": {"L4", "L5"},
        "P4C": {"L3", "L4"}, "P6B": {"L3"}, "P6C": {"L3", "L4"},
        "P6D": {"L3", "L4"}, "P8A": {"L3"}, "P8G": {"L5"},
    }.items():
        assert not (tiers & set(by_id[stage_id]["required_tiers"]))
        assert tiers <= set(by_id[stage_id]["conditional_tiers"])


def test_manifest_sha_playbook_sha_and_next_stage_fail(tmp_path):
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text()); data["manifest_sha256"] = "0" * 64; lp.write_text(json.dumps(data))
    assert not run(lp).valid
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text()); data["playbook_sha256"] = "0" * 64; lp.write_text(json.dumps(data))
    assert not run(lp).valid


def test_next_stage_points_to_first_invalid_receipt_not_entry_count(tmp_path):
    p0a = receipt(tmp_path, "P0A", "PASS")
    p0b = receipt(tmp_path, "P0B", "FAIL", deps=[{
        "id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest(),
    }])
    lp = ledger(tmp_path, ids=("P0A", "P0B"), statuses={"P0A": "PASS", "P0B": "FAIL"})
    data = json.loads(lp.read_text())
    data["next_stage"] = "P0B"
    lp.write_text(json.dumps(data))

    result = run(lp)

    assert not result.valid
    assert result.next_stage == "P0B"
    assert any("P0B: status is not progression-acceptable" in error for error in result.errors)
    assert "next_stage does not match ledger prefix" not in result.errors
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text()); data["next_stage"] = "P0C"; lp.write_text(json.dumps(data))
    assert not run(lp).valid
    lp = ledger(tmp_path)
    p = tmp_path / "receipts/P0A.json"; doc = json.loads(p.read_text()); doc["playbook_sha256"] = "0" * 64; p.write_text(json.dumps(doc))
    data = json.loads(lp.read_text()); data["stages"][0]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp).valid


def test_manifest_hash_pin_rejects_unreviewed_manifest(tmp_path):
    assert validator.MANIFEST_SHA256 == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(MANIFEST.read_bytes() + b"\n")
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text())
    data["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    lp.write_text(json.dumps(data))

    result = run_without_git_reconciliation(lp, manifest_path)
    assert not result.valid
    assert any("pinned reviewed manifest" in error for error in result.errors)
    assert result.next_stage == "P0A"


def test_invalid_stage_status_and_gate_block_next_stage(tmp_path):
    p = receipt(tmp_path, "P0A", "FAIL")
    result = run(ledger(tmp_path))
    assert not result.valid
    assert result.next_stage == "P0A"
    assert any("status is not progression-acceptable" in error for error in result.errors)

    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    gate_name = doc["ledger_validation"]["gate_evidence"][0]["gate"]
    next(gate for gate in doc["ledger_validation"]["gate_evidence"] if gate["gate"] == gate_name)["status"] = "FAIL"
    next(gate for gate in doc["gates"] if gate["name"] == gate_name)["decision"] = "FAIL"
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert not result.valid
    assert result.next_stage == "P0A"
    assert any("failed gate blocks progression" in error for error in result.errors)


def test_missing_required_gate_and_commands_fail(tmp_path):
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["required_gates"] = ["correctness"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    p = tmp_path / "receipts/P0A.json"; doc = json.loads(p.read_text())
    doc["ledger_validation"]["gate_evidence"] = []; p.write_text(json.dumps(doc))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid
    doc = json.loads(p.read_text()); doc["ledger_validation"]["gate_evidence"] = [{"gate":"correctness","status":"PASS"}]
    doc["ledger_validation"]["required_commands"] = []; p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid


def test_conditional_unverified_progresses_only_with_limits(tmp_path):
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["conditional_tiers"] = ["L2"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text()); doc["ledger_validation"]["limitations"] = ["External L2 evidence remains UNVERIFIED"]
    doc["ledger_validation"]["tier_evidence"].append({"tier":"L2","status":"UNVERIFIED"}); p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert run(lp, mp).valid


def test_required_tier_unverified_progresses_only_with_limited_dependency_evidence(tmp_path):
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["required_tiers"] = ["L0"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    log = artifact(tmp_path, "logs/missing-dependency.log",
                   b"COMMAND: pytest focused (dependency unavailable)\nCWD: repo root\nEXIT=1\nModuleNotFoundError: torch\n")
    doc["evidence_artifacts"].append(log)
    doc["ledger_validation"]["limitations"] = [
        "Required tier L0 is UNVERIFIED because a test dependency is missing; target P0D; evidence: logs/missing-dependency.log."
    ]
    doc["ledger_validation"]["tier_evidence"] = [
        {"tier": "L0", "status": "UNVERIFIED"},
        *[{"tier": tier, "status": "UNVERIFIED"} for tier in manifest["stages"][0]["conditional_tiers"]],
    ]
    doc["ledger_validation"]["gate_evidence"] = [
        {"gate": gate, "status": "PASS_WITH_LIMITS" if gate in {"required_checks", "independent_review"} else "PASS",
         "evidence": "SYNTHETIC TEST FIXTURE", "artifact_paths": [], "command_ids": [], "check_ids": []}
        for gate in manifest["stages"][0]["required_gates"]
    ]
    refresh_gates(doc, "P0A")
    failed_command = {
        "command": "pytest focused (dependency unavailable)",
        "complete": True,
        "exit_code": 1,
        "skipped": False,
        "mandatory": False,
        "requirement_id": None,
        "skipped_count": 0,
        "log_path": log["path"],
        "log_sha256": log["sha256"],
    }
    doc["ledger_validation"]["required_commands"].append(failed_command)
    doc["command_results"].append({
        "cwd": "repo root", "command": failed_command["command"], "level": "L1 test",
        "exit": 1, "passed": 0, "failed": 1, "skipped": 0,
        "log_path": log["path"], "log_sha256": log["sha256"], "complete": True,
        "mandatory": False, "requirement_id": None,
    })
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert run(lp, mp).valid

    doc["ledger_validation"]["limitations"] = [
        "Required tier L0 is UNVERIFIED because model license and rights are missing; target P1A; evidence: logs/missing-dependency.log."
    ]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid

    doc["ledger_validation"]["limitations"] = [
        "Required tier L0 is UNVERIFIED because the fixture is missing; target P1A; evidence: logs/missing-dependency.log."
    ]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid


def test_required_tier_unverified_fails_without_limited_check_evidence(tmp_path):
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["required_tiers"] = ["L0"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text()); doc["ledger_validation"]["limitations"] = ["Required tier L0 UNVERIFIED: missing test dependency; target P0D."]
    doc["ledger_validation"]["tier_evidence"] = [{"tier":"L0","status":"UNVERIFIED"}]
    doc["ledger_validation"]["gate_evidence"] = [
        {"gate": gate, "status": "PASS_WITH_LIMITS" if gate in {"required_checks", "independent_review"} else "PASS"}
        for gate in manifest["stages"][0]["required_gates"]
    ]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid
def test_required_tier_unverified_fails(tmp_path):
    manifest = json.loads(MANIFEST.read_text()); manifest["stages"][0]["required_tiers"] = ["L0"]
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text()); doc["ledger_validation"]["limitations"] = ["L0 unavailable"]
    doc["ledger_validation"]["tier_evidence"] = [{"tier":"L0","status":"UNVERIFIED"}]; p.write_text(json.dumps(doc))
    lp = ledger(tmp_path); data = json.loads(lp.read_text()); data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid


def test_cross_stage_ownership_conflict_and_declared_shared_path(tmp_path):
    a = receipt(tmp_path, "P0A", ownership=[{"path":"src/a.py","owner":"one"}])
    b = receipt(tmp_path, "P0B", deps=[{"id":"P0A","receipt_sha256":hashlib.sha256(a.read_bytes()).hexdigest()}], ownership=[{"path":"src/a.py","owner":"two"}])
    lp = tmp_path / "ledger.json"
    def save():
        entries = [{"stage_id":sid,"receipt":f"receipts/{sid}.json","sha256":hashlib.sha256((tmp_path/f"receipts/{sid}.json").read_bytes()).hexdigest()} for sid in ("P0A","P0B")]
        lp.write_text(json.dumps({"schema_version":2,"playbook_sha256":PLAYBOOK_SHA,"manifest_sha256":hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),"next_stage":"P0C","stages":entries,"deferred_worktree_paths":[]}))
    save(); assert not run(lp).valid
    manifest=json.loads(MANIFEST.read_text()); manifest["stages"][1]["shared_paths"]=["src/a.py"]
    mp=tmp_path/"manifest.json"; mp.write_text(json.dumps(manifest)); bdoc=json.loads(b.read_text()); bdoc["ledger_validation"]["dependency_receipt_hashes"]={"P0A":hashlib.sha256(a.read_bytes()).hexdigest()}; b.write_text(json.dumps(bdoc)); save()
    data=json.loads(lp.read_text()); data["manifest_sha256"]=hashlib.sha256(mp.read_bytes()).hexdigest(); lp.write_text(json.dumps(data))
    assert run(lp,mp).valid


def test_mutable_artifact_requires_declared_sharing_and_limitation(tmp_path):
    a = artifact(tmp_path, "evidence/data.json")
    p = receipt(tmp_path, "P0A", artifacts=[{**a, "mutable": True}])
    assert not run(ledger(tmp_path)).valid
    manifest = json.loads(MANIFEST.read_text())
    manifest["stages"][0]["shared_paths"].append("evidence/data.json")
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))

    def save_ledger():
        lp = ledger(tmp_path)
        data = json.loads(lp.read_text())
        data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
        lp.write_text(json.dumps(data))
        return lp

    assert not run(save_ledger(), mp).valid
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["limitations"] = [f"Historical digest is not verifiable for mutable evidence at {a['path']}"]
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    assert run(save_ledger(), mp).valid
def test_mutable_flag_must_be_boolean(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    contract_artifact = next(
        item for item in doc["evidence_artifacts"] if item["path"] == "docs/audits/UPGRADE_CONTRACT.md"
    )
    fake_sha = "0" * 64
    contract_artifact["mutable"] = "false"
    contract_artifact["sha256"] = fake_sha
    doc["contract_sha256"] = fake_sha
    doc["ledger_validation"]["limitations"] = [
        "Historical digest is not verifiable for mutable evidence at docs/audits/UPGRADE_CONTRACT.md",
    ]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_empty_command_name_cannot_satisfy_required_checks(tmp_path):
    receipt(tmp_path, "P0A", checks=[{"command": "", "complete": True, "exit_code": 0, "skipped": False}])
    assert not run(ledger(tmp_path)).valid


def test_reviewer_id_must_be_nonempty_and_independent(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["reviewer"] = {"writer": "implementer"}
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_ownership_normalizes_dot_segments_and_rejects_traversal(tmp_path):
    p0a = receipt(tmp_path, "P0A", ownership=[{"path": "src/a.py", "owner": "P0A"}])
    p0b = receipt(
        tmp_path, "P0B",
        deps=[{"id": "P0A", "receipt_sha256": hashlib.sha256(p0a.read_bytes()).hexdigest()}],
        ownership=[{"path": "src/./a.py", "owner": "P0B"}],
    )
    doc = json.loads(p0b.read_text())
    doc["ledger_validation"]["tier_evidence"].append({"tier": "L2", "status": "PASS"})
    p0b.write_text(json.dumps(doc))
    lp = ledger(tmp_path, ids=("P0A", "P0B"))
    assert not run(lp).valid

    doc = json.loads(p0b.read_text())
    doc["ledger_validation"]["ownership"] = [{"path": "../outside.py", "owner": "P0B"}]
    p0b.write_text(json.dumps(doc))
    lp = ledger(tmp_path, ids=("P0A", "P0B"))
    assert not run(lp).valid


def test_pass_is_rejected_when_any_gate_is_limited(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["gate_evidence"] = [
        {"gate": "correctness", "status": "PASS"},
        {"gate": "independent_review", "status": "PASS_WITH_LIMITS"},
    ]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_l3_rights_reference_must_target_a_rights_artifact(tmp_path):
    model = artifact(tmp_path, "models/model.onnx", b"model")
    license_file = artifact(tmp_path, "licenses/model.txt", b"license")
    p = receipt(tmp_path, "P0A", "PASS", artifacts=[
        {**model, "kind": "model"},
        {**license_file, "kind": "license"},
    ])
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "model", "path": "models/model.onnx", "license_evidence": "models/model.onnx",
        }],
    }]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid


def test_l3_model_claim_accepts_immutable_hashed_license_evidence(tmp_path):
    model = artifact(tmp_path, "models/model.onnx", b"model")
    license_file = artifact(tmp_path, "licenses/model.txt", b"license")
    p = receipt(tmp_path, "P0A", "PASS", artifacts=[
        {**model, "kind": "model"},
        {**license_file, "kind": "license"},
    ])
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "model", "path": "models/model.onnx", "license_evidence": "licenses/model.txt",
        }],
    }]
    p.write_text(json.dumps(doc))
    result = run(ledger(tmp_path))
    assert result.valid, result.errors


def test_l3_nonrights_claim_artifacts_also_require_hashed_evidence(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "benchmark", "path": "missing/benchmark.json",
        }],
    }]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid

    benchmark = artifact(tmp_path, "evidence/benchmark.json", b"benchmark")
    p = receipt(tmp_path, "P0A", "PASS", artifacts=[{**benchmark, "kind": "benchmark"}])
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "benchmark", "path": "evidence/benchmark.json",
        }],
    }]
    p.write_text(json.dumps(doc))
    assert run(ledger(tmp_path)).valid


def test_synthetic_phrase_cannot_be_used_as_l3_origin(tmp_path):
    for origin in ("synthetic test fixture", "mocked", ""):
        benchmark = artifact(tmp_path, "evidence/benchmark.json", b"benchmark")
        p = receipt(tmp_path, "P0A", "PASS", artifacts=[{**benchmark, "kind": "benchmark"}])
        doc = json.loads(p.read_text())
        doc["ledger_validation"]["claims"] = [{
            "level": "L3", "origin": origin, "artifacts": [{
                "kind": "benchmark", "path": "evidence/benchmark.json",
            }],
        }]
        p.write_text(json.dumps(doc))
        result = run(ledger(tmp_path))
        assert not result.valid
        assert any("mock/synthetic origin" in error for error in result.errors)


def test_l3_model_rights_reference_must_be_immutable(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["stages"][0]["shared_paths"].append("licenses/model.txt")
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))
    model = artifact(tmp_path, "models/model.onnx", b"model")
    license_file = artifact(tmp_path, "licenses/model.txt", b"license")
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS", artifacts=[
        {**model, "kind": "model"},
        {**license_file, "kind": "license", "mutable": True},
    ])
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["limitations"].append(
        "Historical digest is not verifiable for mutable evidence at licenses/model.txt"
    )
    for tier in doc["ledger_validation"]["tier_evidence"]:
        if tier["tier"] == "L3":
            tier["status"] = "PASS"
    doc["ledger_validation"]["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "model", "path": "models/model.onnx", "license_evidence": "licenses/model.txt",
        }],
    }]
    refresh_gates(doc, "P0A")
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text())
    data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    lp.write_text(json.dumps(data))
    result = run(lp, mp)
    assert not result.valid
    assert any("immutable referenced license/rights artifact" in error for error in result.errors)


def test_mutable_evidence_cannot_support_l3_claim(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["stages"][0]["shared_paths"].append("evidence/benchmark.json")
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))
    benchmark = artifact(tmp_path, "evidence/benchmark.json", b"benchmark")
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS", artifacts=[
        {**benchmark, "kind": "benchmark", "mutable": True},
    ])
    doc = json.loads(p.read_text())
    meta = doc["ledger_validation"]
    meta["limitations"] = ["Historical digest is not verifiable for mutable evidence"]
    for tier in meta["tier_evidence"]:
        if tier["tier"] == "L3":
            tier["status"] = "PASS"
    meta["claims"] = [{
        "level": "L3", "origin": "runtime", "artifacts": [{
            "kind": "benchmark", "path": "evidence/benchmark.json",
        }],
    }]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text())
    data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid



def test_production_claim_cannot_exceed_unverified_tier_evidence(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["stages"][0]["conditional_tiers"] = ["L3", "L4", "L5"]
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))
    model = artifact(tmp_path, "models/model.onnx", b"model")
    license_file = artifact(tmp_path, "licenses/model.txt", b"license")
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS", artifacts=[
        {**model, "kind": "model"},
        {**license_file, "kind": "license"},
    ])
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["limitations"] = ["L5 hardware evidence remains UNVERIFIED"]
    doc["ledger_validation"]["gate_evidence"].append({
        "gate": "hardware", "status": "UNVERIFIED", "tier": "L5", "conditional": True, "external": True,
    })
    doc["ledger_validation"]["claims"] = [{
        "level": "L5", "origin": "production", "artifacts": [{
            "kind": "model", "path": "models/model.onnx", "license_evidence": "licenses/model.txt",
        }],
    }]
    p.write_text(json.dumps(doc))
    lp = ledger(tmp_path)
    data = json.loads(lp.read_text())
    data["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    lp.write_text(json.dumps(data))
    assert not run(lp, mp).valid
def test_conditional_tier_cannot_be_omitted(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["tier_evidence"] = [
        item for item in doc["ledger_validation"]["tier_evidence"] if item["tier"] != "L3"
    ]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid
def test_duplicate_tier_records_cannot_upgrade_unverified_claims(tmp_path):
    p = receipt(tmp_path, "P0A")
    doc = json.loads(p.read_text())
    doc["ledger_validation"]["tier_evidence"].append({"tier": "L3", "status": "PASS"})
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid
def test_skipped_subtests_require_limited_status(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["skipped"] = 1
    doc["ledger_validation"]["required_commands"][0]["skipped_count"] = 1
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid
    p = receipt(tmp_path, "P0A", "PASS_WITH_LIMITS")
    doc = json.loads(p.read_text())
    doc["command_results"][0]["skipped"] = 1
    doc["ledger_validation"]["required_commands"][0]["skipped_count"] = 1
    doc["ledger_validation"]["limitations"] = ["One synthetic test was skipped"]
    p.write_text(json.dumps(doc))
    assert run(ledger(tmp_path)).valid


def test_contract_only_receipt_has_no_stage_evidence(tmp_path):
    p = receipt(tmp_path, "P0A", "PASS")
    doc = json.loads(p.read_text())
    doc["evidence_artifacts"] = [
        item for item in doc["evidence_artifacts"] if item["path"] == "docs/audits/UPGRADE_CONTRACT.md"
    ]
    p.write_text(json.dumps(doc))
    assert not run(ledger(tmp_path)).valid



def test_code_drift_warns_by_default_and_fails_in_strict_mode(tmp_path):
    path = ledger(tmp_path)
    led = json.loads(path.read_text())
    entry = led["stages"][0]
    receipt_path = tmp_path / entry["receipt"]
    doc = json.loads(receipt_path.read_text())
    code = artifact(tmp_path, "app/roop/thing.py", b"reviewed")
    report = artifact(tmp_path, "docs/audits/2027-v5/note.md", b"reviewed")
    doc["artifact_sha256"] = [code, report]
    receipt_path.write_text(json.dumps(doc))
    entry["sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(led))
    drift = "P0A: top-level artifact SHA mismatch: "

    (tmp_path / "app/roop/thing.py").write_bytes(b"edited later")
    lenient = validator._validate(path, validator.DEFAULT_MANIFEST, tmp_path, reconcile_git=False)
    strict = validator._validate(path, validator.DEFAULT_MANIFEST, tmp_path, reconcile_git=False, strict=True)
    assert drift + "app/roop/thing.py" in lenient.warnings
    assert drift + "app/roop/thing.py" not in lenient.errors
    assert drift + "app/roop/thing.py" in strict.errors

    (tmp_path / "docs/audits/2027-v5/note.md").write_bytes(b"edited later")
    lenient = validator._validate(path, validator.DEFAULT_MANIFEST, tmp_path, reconcile_git=False)
    assert drift + "docs/audits/2027-v5/note.md" in lenient.errors


def test_only_product_source_files_may_drift():
    assert validator._is_product_path("app/roop/core.py")
    assert validator._is_product_path(".github/workflows/ci.yml")
    assert validator._is_product_path("app/requirements-ci.txt")
    assert validator._is_product_path("install.js")
    for record in ("tests/fixtures/result.json", "scripts/run.log", "app/output.txt",
                   "tools/report.md", "docs/audits/2027-v5/evidence/runner.py", "../app/x.py", "notes.txt"):
        assert not validator._is_product_path(record), record
