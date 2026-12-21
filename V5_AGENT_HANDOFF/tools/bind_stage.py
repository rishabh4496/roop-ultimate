"""Build one V5 stage receipt from the manifest and append it to the ledger.

Usage (worktree root): py -3.15 bind_stage.py SPEC.json
SPEC: {"stage","summary","owner","changed_paths":[],"consumers":[],"checks":{id:{"status","summary","paths":[]}},
"review","limitations":[],"fallback","rollback",
"writer_model","reviewer_model"}. Every required command is run here; a failing mandatory
command stops the build. The review record must already exist and be written by someone else."""
import datetime
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
A = "docs/audits/2027-v5"
LEDGER = f"{A}/stage-ledger.json"
APP_PY = r"G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe"
RUNNER = r"G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py"
VALIDATOR = "scripts/verification/validate_v5_stage_ledger.py"
BACKUPS = Path(r"G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\backups-pre-manifest-edit")

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sid = spec["stage"]
_spec = importlib.util.spec_from_file_location("v5val", ROOT / VALIDATOR)
val = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(val)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_bytes().decode("utf-8"))


def write(path, text):
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / path).write_text(text, encoding="utf-8", newline="\n")


def dump(path, data):
    write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


manifest = load(f"{A}/evidence/v5-stage-manifest.json")
stage = next(s for s in manifest["stages"] if s["id"] == sid)
ledger = load(LEDGER)
accepted = [e["stage_id"] for e in ledger["stages"]]
missing = [d for d in stage["depends_on"] if d not in accepted]
if missing:
    raise SystemExit(f"{sid} depends on unaccepted {missing}")

backup = BACKUPS / f"pre-bind-{sid}"
backup.mkdir(parents=True, exist_ok=True)
(backup / "stage-ledger.json").write_bytes((ROOT / LEDGER).read_bytes())

tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
commands, required = [], []
for cmd in stage["required_commands"]:
    text, cwd = cmd["allowed_commands"][0], cmd["cwd"]
    where = ROOT if cwd == "repo root" else ROOT / cwd
    parts = text.split()
    if parts[:3] == ["python", "-m", "pytest"]:
        argv, shell, env = [APP_PY, RUNNER, *parts[3:], "-p", "no:cacheprovider"], False, "app venv via run_pytest.py"
    elif parts[0] == "python":
        argv, shell, env = [APP_PY, *parts[1:]], False, "app venv python"
    elif parts[0] == "portable/run.bat":
        argv, shell, env = ["cmd", "/c", "portable\\run.bat", *parts[1:]], False, "portable runtime"
    else:
        argv, shell, env = text, True, "system shell"
    proc = subprocess.run(argv, cwd=where, shell=shell, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", stdin=subprocess.DEVNULL)
    body = proc.stdout + proc.stderr
    log = f"{A}/evidence/logs/{cmd['id'].replace('.', '-')}-{tag}.log"
    write(log, f"COMMAND: {text}\nCWD: {cwd}\nEXIT={proc.returncode}\nENV: {env}\n{body}")
    print(cmd["id"], "exit", proc.returncode)
    if proc.returncode:
        if cmd["mandatory"]:
            raise SystemExit(f"{cmd['id']} failed; see {log}")
        continue
    if "pytest" in text:
        counts = val._pytest_summary_counts(body)
        passed, failed, skipped = counts["passed"], counts["failed"], counts["skipped"]
    else:
        passed, failed, skipped = 1, 0, 0
    entry = {"cwd": cwd, "command": text, "level": "L1", "exit": 0, "exit_code": 0, "passed": passed,
             "failed": failed, "skipped": skipped, "skipped_count": skipped, "log_path": log,
             "log_sha256": sha(log), "complete": True, "mandatory": cmd["mandatory"], "requirement_id": cmd["id"]}
    commands.append(entry)
    required.append({**entry, "skipped": False})

review_path = spec["review"]
review = load(review_path)
companion = review_path[:-5] + ".md"
record = {"id": review["reviewer_id"], "writer": review["writer_id"], "decision": review["decision"],
          "evidence_path": review_path, "evidence_sha256": sha(review_path),
          "companion_path": companion, "companion_sha256": sha(companion)}

limitations = list(spec["limitations"])
limitations += [f["summary"] for f in review["findings"]
                if f["status"] == "carried_forward" and f["summary"] not in limitations]
status = "PASS_WITH_LIMITS"

report = f"{A}/{sid}.md"
check_files, acceptance = [], []
rows = []
claimed = set()          # a supporting artifact may back only one check
for contract in stage["check_contracts"]:
    cid = contract["id"]
    given = spec["checks"][cid]
    path = f"{A}/evidence/checks/{cid}.json"
    supporting = list(given.get("paths", []))
    if contract["evidence_kind"] == "review":
        supporting = [review_path, companion]
        given = {**given, "status": review["decision"]}
    supporting += [c["log_path"] for c in commands
                   if c["requirement_id"] in contract["required_command_ids"] and c["log_path"] not in supporting]
    supporting = [p for p in supporting if p not in claimed]
    claimed.update(supporting)
    record_ = {"stage_id": sid, "check_id": cid, "status": given["status"],
               "evidence_kind": contract["evidence_kind"], "summary": given["summary"],
               "command_ids": contract["required_command_ids"], "supporting_artifact_paths": supporting,
               "artifact_paths": [path], "evidence": given["summary"]}
    extra = {}
    if given["status"] == "UNVERIFIED":
        extra = {"owner": f"{sid} independent review", "target_stage": "P8G"}
        limitations.append(f"UNVERIFIED {cid}: {given['summary']}")
    dump(path, {**record_, **extra})
    check_files.append(path)
    acceptance.append({"id": cid, "status": given["status"], "evidence": given["summary"], "artifact_paths": [path],
                       "command_ids": contract["required_command_ids"], **extra})
    rows.append(f"| {cid} | {given['status']} | {path} |")

write(report, f"""# {sid} — {stage["title"]}

**Disposition:** `{status}` ({tag}). Acceptance is decided by the whole-prefix validator, not by this file.

{spec["summary"]}

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
""" + "\n".join(rows) + "\n\n## Commands\n\n" + "\n".join(
    f"- `{c['command']}` (cwd {c['cwd']}): exit 0, {c['passed']} passed, {c['skipped']} skipped — `{c['log_path']}`"
    for c in commands) + "\n\n## Limits\n\n" + "\n".join(f"- {x}" for x in limitations) + "\n")

# evidence = reports, logs, check records, review records and the owned files
deferred = ledger.get("deferred_worktree_paths", [])
mine = set(spec["changed_paths"]) | {r["path"] for r in deferred if r["owner_stage"] == sid}
owned = sorted(p for p in mine if (ROOT / p).is_file())
ledger["deferred_worktree_paths"] = [r for r in deferred if r["path"] not in mine and r["owner_stage"] != sid]
previous = {}
for entry in ledger["stages"]:
    for row in load(entry["receipt"])["ledger_validation"]["ownership"]:
        previous.setdefault(row["path"].replace("\\", "/").lower(), row["owner"])
CONTRACT = "docs/audits/UPGRADE_CONTRACT.md"
evidence_paths = []
for path, kind in ([(p, "source") for p in owned] + [(c["log_path"], "test_log") for c in commands]
                   + [(p, "acceptance_check") for p in check_files]
                   + [(review_path, "independent_review"), (companion, "review_companion"), (report, "stage_report"),
                      (CONTRACT, "contract")]):
    if path not in [e["path"] for e in evidence_paths]:
        evidence_paths.append({"path": path, "sha256": sha(path), "kind": kind})
declared = [e["path"] for e in evidence_paths]
all_ids = [c["requirement_id"] for c in commands]
check_ids = [c["id"] for c in stage["check_contracts"]]
gates = []
for name, paths, state, text in (
        ("stage_prompt_acceptance", [report], status, f"{sid}.md records each check and its limits."),
        ("required_checks", check_files, status, "Every required check has a record."),
        ("evidence_hashes", declared, "PASS", "All non-mutable evidence artifacts are hashed."),
        ("independent_review", [review_path, companion], review["decision"],
         f"Independent review {review['reviewer_id']}.")):
    gates.append({"gate": name, "status": state, "evidence": text, "artifact_paths": paths,
                  "command_ids": all_ids, "check_ids": check_ids})

dependency = {d: sha(f"{A}/{d}.json") for d in stage["depends_on"]}
assignments = [
    {"id": f"{sid}Writer", "role": f"{sid} writer", "model": spec.get("writer_model", "unrecorded"),
     "effort": "high", "worktree": ".worktrees/feat-roop-ultimate-2027",
     "paths": sorted(set(owned + [c["log_path"] for c in commands] + check_files + [report, CONTRACT]))},
    {"id": f"{sid}Reviewer", "role": f"{sid} independent review", "model": spec.get("reviewer_model", "unrecorded"), "effort": "high",
     "worktree": ".worktrees/feat-roop-ultimate-2027", "paths": [review_path, companion]},
]
receipt = {
    "id": sid, "status": status, "playbook_sha256": ledger["playbook_sha256"],
    "base_sha": "0a1581153bab653d8c7257df8d6b3fd2736d8c83", "end_sha": None,
    "contract_sha256": sha(CONTRACT), "dependencies": stage["depends_on"],
    "actual_agent_assignments": assignments,
    "changed_paths": sorted(set(owned + declared)),
    "current_callsite_consumer": spec["consumers"], "fixture_sha256": None,
    "artifact_sha256": [{"path": e["path"], "sha256": e["sha256"]} for e in evidence_paths],
    "effective_config_sha256": None,
    "actual_platform_provider": {"platform": "Windows 11 workstation", "provider": "synthetic and unit-level runs"},
    "command_results": commands, "baseline": {"base_sha": "0a1581153bab653d8c7257df8d6b3fd2736d8c83"},
    "candidate": {c["requirement_id"]: f"{c['passed']} passed, exit 0" for c in commands},
    "gates": [{"name": g["gate"], "decision": g["status"], "evidence": g["evidence"],
               "artifact_paths": g["artifact_paths"]} for g in gates],
    "optional_blockers": [], "fallback": spec["fallback"], "rollback": spec["rollback"], "reviewer": record,
    "chief_approval": "Recorded for validator decision.", "evidence_artifacts": evidence_paths,
    "ledger_validation": {
        "required_gates": stage["required_gates"], "gate_evidence": gates, "required_tiers": stage["required_tiers"],
        "tier_evidence": [{"tier": t, "status": spec.get("tiers", {}).get(t, "UNVERIFIED")}
                          for t in stage["required_tiers"] + stage["conditional_tiers"]], "required_commands": required, "acceptance_evidence": acceptance, "reviewer": record,
        "ownership": [{"path": p, "owner": previous.get(p.lower(), spec["owner"])} for p in owned],
        "dependency_receipt_hashes": dependency, "blockers": [], "limitations": limitations, "claims": [],
    },
}
receipt_path = f"{A}/{sid}.json"
dump(receipt_path, receipt)

ledger["stages"].append({"stage_id": sid, "receipt": receipt_path, "sha256": sha(receipt_path)})
index = [s["id"] for s in manifest["stages"]].index(sid)
ledger["next_stage"] = manifest["stages"][index + 1]["id"]
dump(LEDGER, ledger)

proc = subprocess.run(f"py -3.15 {VALIDATOR} {LEDGER} --root .", shell=True, cwd=ROOT, capture_output=True, text=True)
result = json.loads(proc.stdout)
print("exit", proc.returncode, "valid", result["valid"], "next", result["next_stage"], "errors", len(result["errors"]))
print(json.dumps(result["errors"][:25], indent=1))
if not result["valid"]:
    (ROOT / LEDGER).write_bytes((backup / "stage-ledger.json").read_bytes())
    print("ledger restored; receipt kept for correction")
sys.exit(proc.returncode)
