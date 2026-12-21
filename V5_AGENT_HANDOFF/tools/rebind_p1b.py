"""Requalify P1B: run its two required commands, bind them and the new independent review, add it to the ledger.

Run from the worktree root with py -3.15. Source-file evidence hashes are left as last reviewed
(the lenient gate reports later source edits as warnings); reports, records and logs are re-hashed."""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
A = "docs/audits/2027-v5"
P1B = f"{A}/P1B.json"
LEDGER = f"{A}/stage-ledger.json"
REVIEW = f"{A}/evidence/reviews/P1B-independent-review-20261220-fixed"
APP_PY = r"G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe"
RUNNER = r"G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py"
BACKUP = Path(r"G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\backups-pre-manifest-edit\pre-requalify\stage-ledger.json")
VALIDATE = f"py -3.15 scripts/verification/validate_v5_stage_ledger.py {LEDGER} --root ."


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_bytes().decode("utf-8"))


def save(path, data):
    raw = (ROOT / path).read_bytes()
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if b"\r\n" in raw:
        text = text.replace("\n", "\r\n")
    (ROOT / path).write_bytes(text.encode("utf-8"))


tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
doc = load(P1B)
meta = doc["ledger_validation"]
review = load(REVIEW + ".json")


def bind_evidence(path, kind):
    digest = sha(path)
    item = next((x for x in doc["evidence_artifacts"] if x["path"] == path), None)
    if item is None:
        doc["evidence_artifacts"].append({"path": path, "sha256": digest, "kind": kind})
    else:
        item["sha256"] = digest
    for x in doc["artifact_sha256"]:
        if x["path"] == path:
            x["sha256"] = digest


new_logs = []
for rid, argv_tail in (("P1B.safe-acquisition-tests", None), ("P1B.compileall", None)):
    top = next(c for c in doc["command_results"] if c["requirement_id"] == rid)
    nested = next(c for c in meta["required_commands"] if c["requirement_id"] == rid)
    command = top["command"]
    parts = command.split()[1:]                       # drop "python"
    if parts[:2] == ["-m", "pytest"]:
        argv = [APP_PY, RUNNER, *parts[2:], "-p", "no:cacheprovider"]
    else:
        argv = [APP_PY, *parts]
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    body = p.stdout + p.stderr
    log = f"{A}/evidence/logs/{rid.replace('.', '-')}-{tag}.log"
    (ROOT / log).write_text(
        f"COMMAND: {command}\nCWD: repo root\nEXIT={p.returncode}\n"
        "ENV: app venv python 3.10.20 (pytest through V5_AGENT_HANDOFF/tools/run_pytest.py, numpy 1.26.4 asserted, "
        f"cache provider off)\n{body}", encoding="utf-8", newline="\n")
    print(rid, p.returncode, body.strip().splitlines()[-1] if body.strip() else "(no output)")
    if p.returncode:
        raise SystemExit(f"{rid} failed; see {log}")
    if "pytest" in command:
        import importlib.util
        spec = importlib.util.spec_from_file_location("v5val", ROOT / "scripts/verification/validate_v5_stage_ledger.py")
        val = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(val)
        s = val._pytest_summary_counts(body)
        passed, failed, skipped = s["passed"], s["failed"], s["skipped"]
    else:
        passed, failed, skipped = 1, 0, 0
    old = top["log_path"]
    top.update(log_path=log, log_sha256=sha(log), exit=0, exit_code=0, passed=passed, failed=failed,
               skipped=skipped, skipped_count=skipped, complete=True)
    nested.update(log_path=log, log_sha256=sha(log), exit_code=0, passed=passed, failed=failed,
                  skipped_count=skipped, skipped=False, complete=True)
    bind_evidence(log, "test_log")
    new_logs.append(log)
    for gates in (meta["gate_evidence"], doc["gates"]):
        for g in gates:
            if g.get("artifact_paths") and old in g["artifact_paths"]:
                g["artifact_paths"] = [log if r == old else r for r in g["artifact_paths"]]

bind_evidence(REVIEW + ".json", "independent_review")
bind_evidence(REVIEW + ".md", "review_companion")

record = {"id": review["reviewer_id"], "writer": review["writer_id"], "decision": review["decision"],
          "evidence_path": REVIEW + ".json", "evidence_sha256": sha(REVIEW + ".json"),
          "companion_path": REVIEW + ".md", "companion_sha256": sha(REVIEW + ".md")}
doc["reviewer"] = dict(record)
meta["reviewer"] = dict(record)
for gates, key in ((meta["gate_evidence"], "gate"), (doc["gates"], "name")):
    for g in gates:
        if g.get(key) == "independent_review":
            g["artifact_paths"] = [REVIEW + ".json", REVIEW + ".md"]
            g["status"] = review["decision"]

limits = []
for text in meta["limitations"]:
    if text not in limits:
        limits.append(text)
limits += [f["summary"] for f in review["findings"] if f["status"] == "carried_forward" and f["summary"] not in limits]
note = ("The 20261220 fixed review covers acquisition, admission, quarantine, TLS and the required commands. Loader, "
        "UI and CI files in the P1B path list edited after the 1057Z review have not been re-reviewed.")
if note not in limits:
    limits.append(note)
meta["limitations"] = limits

check_path = f"{A}/evidence/checks/P1B.INDEPENDENT-REVIEW.json"
check = load(check_path)
check.update(status=review["decision"],
             summary="Re-review after the quarantine race and cleanup fixes returned PASS_WITH_LIMITS; an earlier "
                     "review the same day returned FAIL and is kept. " + note,
             supporting_artifact_paths=[REVIEW + ".json", REVIEW + ".md"],
             evidence=f"Independent review {review['reviewer_id']} decision {review['decision']}.")
save(check_path, check)
bind_evidence(check_path, "acceptance_check")

report = ROOT / f"{A}/P1B.md"
text = report.read_text(encoding="utf-8")
head, rest = text.split("\n", 1)
report.write_text(f"""{head}

## Requalification {tag}

The gate is lenient by the owner's choice: source edited after review is a warning. Acceptance is decided by the whole-prefix validator.

- Review `P1BReviewer_20261220_current` returned **FAIL** (quarantine race; intermittent test cleanup failure). Both were fixed: one locked `repair_artifact` used by both callers, a two-writer test, and tolerant temp cleanup.
- Re-review `{review["reviewer_id"]}` returned **{review["decision"]}**: `{REVIEW}.json`. Its carried limits are listed in P1B.json.
- Required commands rerun for this receipt: {", ".join(f"`{p}`" for p in new_logs)}.
- {note}
- `P1B-PINNED-ARTIFACT-SMOKE` stays UNVERIFIED: no real model was downloaded.

The sections below are earlier history.
{rest}""", encoding="utf-8", newline="\n")
bind_evidence(f"{A}/P1B.md", "stage_report")

added = [*new_logs, REVIEW + ".json", REVIEW + ".md"]
doc["changed_paths"] = sorted(set(doc["changed_paths"]) | set(added))
for role, model, paths in (("P1B independent review", "claude-haiku-5-5", [REVIEW + ".json", REVIEW + ".md"]),
                           ("P1B quarantine fix writer", "claude-haiku-5-5",
                            ["app/roop/model_integrity.py", "app/roop/utilities.py",
                             "app/tests/test_model_integrity.py", "app/tests/test_install_state.py", *new_logs])):
    entry = next((a for a in doc["actual_agent_assignments"] if a["role"] == role), None)
    if entry is None:
        entry = {"id": role.replace(" ", ""), "role": role, "model": model, "effort": "high",
                 "worktree": ".worktrees/feat-roop-ultimate-2027", "paths": []}
        doc["actual_agent_assignments"].append(entry)
    entry["paths"] = sorted(set(entry["paths"]) | set(paths))

for dep in doc["dependencies"]:
    if isinstance(dep, dict) and dep.get("stage_id") == "P1A" and "sha256" in dep:
        dep["sha256"] = sha(f"{A}/P1A.json")
hashes = meta["dependency_receipt_hashes"]
if isinstance(hashes, dict) and "P1A" in hashes:
    hashes["P1A"] = sha(f"{A}/P1A.json")

declared = [x["path"] for x in doc["evidence_artifacts"] if not x.get("mutable")]
for gates, key in ((meta["gate_evidence"], "gate"), (doc["gates"], "name")):
    for g in gates:
        if g.get(key) == "evidence_hashes" and g.get("artifact_paths"):
            g["artifact_paths"] = declared
save(P1B, doc)

entry = next(e for e in json.loads(BACKUP.read_text(encoding="utf-8"))["stages"] if e["stage_id"] == "P1B")
entry["sha256"] = sha(P1B)
ledger = load(LEDGER)
ledger["stages"] = [e for e in ledger["stages"] if e["stage_id"] != "P1B"] + [entry]
ledger["next_stage"] = "P1C"
save(LEDGER, ledger)

p = subprocess.run(VALIDATE, shell=True, cwd=ROOT, capture_output=True, text=True)
result = json.loads(p.stdout)
print("exit", p.returncode, "valid", result["valid"], "next", result["next_stage"],
      "errors", len(result["errors"]), "warnings", len(result["warnings"]))
print(json.dumps(result["errors"][:25], indent=1))
sys.exit(p.returncode)
