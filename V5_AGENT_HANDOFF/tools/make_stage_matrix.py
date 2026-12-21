"""Regenerate STAGE_MATRIX.md, SNAPSHOT.json and LEDGER_VALIDATION_CURRENT.json from live files.

Usage (worktree root): py -3.15 G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF/tools/make_stage_matrix.py
Runs the whole-prefix validator; reads the newest full-suite log in V5_AGENT_HANDOFF/logs for failure counts.
Nothing in the worktree is written."""
import collections
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
HANDOFF = Path(__file__).resolve().parents[1]
A = ROOT / "docs/audits/2027-v5"
manifest = json.loads((A / "evidence/v5-stage-manifest.json").read_text(encoding="utf-8"))
ledger = json.loads((A / "stage-ledger.json").read_text(encoding="utf-8"))
accepted = [e["stage_id"] for e in ledger["stages"]]
proc = subprocess.run([sys.executable, "scripts/verification/validate_v5_stage_ledger.py",
                       "docs/audits/2027-v5/stage-ledger.json", "--root", "."], capture_output=True, text=True)
result = json.loads(proc.stdout)

logs = sorted((HANDOFF / "logs").glob("full-suite-*.log"), key=lambda p: p.stat().st_mtime)
bad = collections.Counter()
summary = "no full-suite log"
if logs:
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    for kind, name in re.findall(r"^(FAILED|ERROR) ([^:\s]+)", text, re.M):
        bad[name.replace("\\", "/")] += 1
    totals = re.findall(r"^.*\b\d+ passed.*$", text, re.M)
    summary = f"{logs[-1].name}: {totals[-1] if totals else 'no totals line (run incomplete)'}"

stages = manifest["stages"]
assert len(stages) == 42 and len({s["id"] for s in stages}) == 42
lines = ["# V5 stage matrix (generated — do not hand-edit)", "",
         f"Generated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M UTC} by tools/make_stage_matrix.py.",
         f"Validator: exit {proc.returncode}, valid={result['valid']}, next_stage={result['next_stage']}, "
         f"errors {len(result['errors'])}, warnings {len(result['warnings'])}.",
         f"Accepted {len(accepted)} of 42: {', '.join(accepted)}.",
         f"Last full suite: {summary}", "",
         "A stage is accepted only when it is in the ledger AND the validator run is valid. "
         "Test counts below come from the full-suite log and are not stage acceptance.", "",
         "| Stage | Status | Title | Depends on |", "|---|---|---|---|"]
for s in stages:
    state = "ACCEPTED" if s["id"] in accepted else ("NEXT" if s["id"] == result["next_stage"] else "open")
    lines.append(f"| {s['id']} | {state} | {s['title']} | {', '.join(s['depends_on']) or '-'} |")

for s in stages:
    sid = s["id"]
    lines += ["", f"## {sid} — {s['title']}", "",
              f"- Status: {'ACCEPTED (receipt docs/audits/2027-v5/%s.json)' % sid if sid in accepted else 'not accepted'}",
              f"- Depends on: {', '.join(s['depends_on']) or '-'}",
              f"- Required tiers: {', '.join(s['required_tiers']) or '-'}; conditional: {', '.join(s['conditional_tiers']) or '-'}",
              "- Playbook: " + ", ".join(sorted({c["playbook_anchor"] for c in s["check_contracts"]}))]
    for cmd in s["required_commands"]:
        line = cmd["allowed_commands"][0]
        base = ROOT if cmd["cwd"] == "repo root" else ROOT / cmd["cwd"]
        files = re.findall(r"[\w./-]*test_[\w-]+\.py", line)
        missing = [f for f in files if not (base / f).is_file()]
        failing = [f"{f} ({n})" for f in files for n in [bad.get((base / f).relative_to(ROOT).as_posix(), 0)] if n]
        lines.append(f"- Command `{cmd['id']}` (cwd {cmd['cwd']}{', mandatory' if cmd['mandatory'] else ''}): `{line}`")
        if missing:
            lines.append(f"  - MISSING test files (to be written): {', '.join(missing)}")
        if failing:
            lines.append(f"  - Failing/erroring in last full suite: {', '.join(failing)}")
    lines.append("- Checks (id — evidence kind — may stay UNVERIFIED):")
    lines += [f"  - {c['id']} — {c['evidence_kind']} — {'yes' if c['allow_unverified'] else 'no'}"
              for c in s["check_contracts"]]
    reviews = sorted(p.name for p in (A / "evidence/reviews").glob(f"{sid}-*.json"))
    lines.append(f"- Review records: {', '.join(reviews) if reviews else 'none'}")

(HANDOFF / "STAGE_MATRIX.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
ledger_sha = hashlib.sha256((A / "stage-ledger.json").read_bytes()).hexdigest()
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = len(subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True,
                           text=True).stdout.splitlines())
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
snapshot = {"updated_utc": now, "worktree": str(ROOT), "branch": "feat/roop-ultimate-2027", "head": head,
            "status_entries": dirty, "stages_total": 42, "accepted": accepted, "next_stage": result["next_stage"],
            "ledger_sha256": ledger_sha, "full_suite": summary, "active_sub_agents": 0, "committed": False}
(HANDOFF / "SNAPSHOT.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
(HANDOFF / "LEDGER_VALIDATION_CURRENT.json").write_text(json.dumps(
    {"checked_utc": now, "exit": proc.returncode, "valid": result["valid"], "next_stage": result["next_stage"],
     "errors": result["errors"], "warnings_count": len(result["warnings"]), "accepted_prefix": accepted,
     "ledger_next_stage_pointer": ledger.get("next_stage"), "ledger_sha256": ledger_sha, "stale": False},
    indent=2) + "\n", encoding="utf-8")
print("wrote matrix;", result["valid"], result["next_stage"], len(accepted), summary)
