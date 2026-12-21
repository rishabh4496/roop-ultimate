"""Build lenient bind specs from the stage-audit logs.  py -3.15 make_specs.py <stage>... (from the worktree root)

Reads V5_AGENT_HANDOFF/specs/limits.json {stage: {"status", "limits": [...], "extra_logs": {gate: [log, command]}, "note"}}
and the newest <command-id>.log per manifest pytest command under logs/<dir>; writes specs/<stage>.lenient.json."""
import json, re, sys
from pathlib import Path

H = Path("G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF")
man = json.load(open("docs/audits/2027-v5/evidence/v5-stage-manifest.json", encoding="utf-8"))
limits = json.load(open(H / "specs/limits.json", encoding="utf-8"))
COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|deselected|xfailed)")

def counts(log):
    lines = [l for l in Path(log).read_text(encoding="utf-8", errors="replace").splitlines() if COUNT.search(l)]
    return {("error" if k.startswith("error") else k): int(n) for n, k in COUNT.findall(lines[-1])}

def gate(command, log):
    c = counts(log)
    return {"decision": "PASS" if c.get("failed", 0) == 0 and "error" not in c else "FAIL", "command": command,
            "exit": 0 if c.get("failed", 0) == 0 and "error" not in c else 1, "passed": c.get("passed", 0),
            "failed": c.get("failed", 0), "skipped": c.get("skipped", 0), "level": "L1", "log_src": str(log)}

for sid in sys.argv[1:]:
    cfg = limits[sid]
    st = next(s for s in man["stages"] if s["id"] == sid)
    gates = {}
    for rc in st["required_commands"]:
        log = H / "logs" / cfg.get("dir", "stage-audit-r2") / f"{rc['id']}.log"
        if rc["id"] in cfg.get("unverified_ids", {}):
            gates[rc["id"]] = {"decision": "UNVERIFIED", "reason": cfg["unverified_ids"][rc["id"]]}
        elif rc["id"] in cfg.get("skip_ids", []):
            continue
        elif log.exists():
            gates[rc["id"]] = gate(rc["allowed_commands"][0], log)
    for name, (log, command) in cfg.get("extra_logs", {}).items():
        gates[name] = gate(command, H / "logs" / log)
    for name, (log, command, code) in cfg.get("exit_logs", {}).items():  # exit code recorded by the runner (non-pytest logs)
        gates[name] = {"decision": "PASS" if code == 0 else "FAIL", "command": command, "exit": code, "passed": 0, "failed": 0 if code == 0 else 1,
                       "skipped": 0, "level": "L1", "log_src": str(H / "logs" / log)}
    for name, reason in cfg.get("unverified", {}).items():
        gates[name] = {"decision": "UNVERIFIED", "reason": reason}
    spec = {"stage": sid, "status": cfg["status"], "gates": gates,
            "carried_forward_unverified": cfg["limits"], "note": cfg.get("note", "")}
    (H / f"specs/{sid}.lenient.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(sid, {k: (v["decision"], v.get("passed")) for k, v in gates.items()})
