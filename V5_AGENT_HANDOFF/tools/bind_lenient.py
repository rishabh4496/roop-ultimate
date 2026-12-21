"""Bind the next ledger stage with a lenient-gate receipt (receipt_mode "lenient", V5_LEDGER_PY semantics).

Run from the worktree root:  py -3.15 V5_AGENT_HANDOFF/tools/bind_lenient.py spec.json
spec.json: {"stage": "P2C", "status": "PASS|PASS_WITH_LIMITS|PASS_CORE_WITH_OPTIONAL_BLOCKERS",
  "gates": {"name": {"decision": "PASS", "command": "...", "exit": 0, "passed": N, "failed": 0, "skipped": N,
                     "level": "L1", "log_src": "<absolute path of the real log>"}},
  "carried_forward_unverified": ["..."], "extra_changed_paths": ["repo/relative.py"], "note": "...",
    "reverified_from_prior_run": false, "claim_unowned_changes": false}
It copies each log_src into docs/audits/2027-v5/evidence/logs (hash recorded), moves this stage's deferred
worktree paths into the receipt, appends the ledger entry, runs the validator, and restores the old ledger if
the result is not valid. It never edits another stage's receipt."""
import datetime, hashlib, importlib.util, json, shutil, sys
from pathlib import Path

ROOT = Path.cwd()
A = ROOT / "docs/audits/2027-v5"
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
vs = importlib.util.spec_from_file_location("v5val", ROOT / "scripts/verification/validate_v5_stage_ledger.py")
val = importlib.util.module_from_spec(vs)
vs.loader.exec_module(val)

ledger_path = A / "stage-ledger.json"
manifest_path = A / "evidence/v5-stage-manifest.json"
ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
order = json.loads(manifest_path.read_text(encoding="utf-8"))["stage_order"]
sid = spec["stage"]
if ledger["next_stage"] != sid or order[len(ledger["stages"])] != sid:
    sys.exit(f"{sid} is not the next stage (ledger next_stage={ledger['next_stage']})")

gates = {}
for name, gate in spec["gates"].items():
    gate = dict(gate)
    src = gate.pop("log_src", None)
    if src:
        dest = A / "evidence/logs" / f"{sid}-{name}.log"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        gate["log_path"] = dest.relative_to(ROOT).as_posix()
        gate["log_sha256"] = val._sha(dest)
    gates[name] = gate

owned = [r["path"] for r in ledger["deferred_worktree_paths"] if r["owner_stage"] == sid]
paths = {p.replace("\\", "/") for p in owned + spec.get("extra_changed_paths", [])}
# Lenient ownership: claim every live change that no accepted receipt or deferred stage already owns.
taken = {val._ownership_key(p) for e in ledger["stages"] for p in json.loads((ROOT / e["receipt"]).read_text(encoding="utf-8")).get("changed_paths", [])}
taken |= {val._ownership_key(r["path"]) for r in ledger["deferred_worktree_paths"]}
claim_unowned = spec.get("claim_unowned_changes", True)
if type(claim_unowned) is not bool:
    sys.exit("claim_unowned_changes must be true or false")
auto = ([path for key, path in val._git_changed_paths(ROOT, val.BASE_SHA).items() if key not in taken]
        if claim_unowned else [])
paths = sorted(paths | {p.replace("\\", "/") for p in auto})
receipt = {
    "id": sid, "receipt_mode": "lenient", "status": spec["status"],
    "playbook_sha256": val.LENIENT_PLAYBOOK_SHA, "base_sha": val.BASE_SHA,
    "changed_paths": paths, "gates": gates,
    "carried_forward_unverified": spec.get("carried_forward_unverified", []),
    "reverified_from_prior_run": bool(spec.get("reverified_from_prior_run", False)),
    "note": spec.get("note", ""), "unowned_changes_claimed_at_bind": len(auto),
    "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
receipt_path = A / f"{sid}.json"
old_ledger_text = ledger_path.read_text(encoding="utf-8")
receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
ledger["stages"].append({"stage_id": sid, "receipt": receipt_path.relative_to(ROOT).as_posix(),
                         "sha256": val._sha(receipt_path)})
ledger["deferred_worktree_paths"] = [r for r in ledger["deferred_worktree_paths"] if r["owner_stage"] != sid]
done = len(ledger["stages"])
ledger["next_stage"] = order[done] if done < len(order) else None
ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
result = val.validate_ledger(ledger_path, manifest_path=manifest_path, root=ROOT)
print(json.dumps({"stage": sid, "valid": result.valid, "errors": result.errors[:10], "next_stage": result.next_stage,
                  "warnings": len(result.warnings), "moved_deferred": len(owned)}, indent=1))
if not result.valid:
    ledger_path.write_text(old_ledger_text, encoding="utf-8")
    receipt_path.unlink()
    sys.exit("not valid: ledger restored, receipt removed")
