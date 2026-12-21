"""Run each manifest stage's own pytest command(s) once and summarise (lenient-gate re-verification).

Run from the worktree root with the app venv Python (it re-invokes tools/run_pytest.py):
  app\\env\\Scripts\\python.exe V5_AGENT_HANDOFF\\tools\\audit_stages.py [P2C P2D ...]
Writes V5_AGENT_HANDOFF/logs/stage-audit/<ID>.log and stage-audit-summary.json. Non-pytest commands
(npm, git, benchmarks) are recorded NOT_RUN; they never change the exit code."""
import json, re, shlex, subprocess, sys, time
from pathlib import Path

HAND = Path(__file__).resolve().parents[1]
RUNNER = HAND / "tools" / "run_pytest.py"
import os
OUT = HAND / "logs" / os.environ.get("AUDIT_DIR", "stage-audit")
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.load(open("docs/audits/2027-v5/evidence/v5-stage-manifest.json", encoding="utf-8"))
only = set(sys.argv[1:])
COUNT = re.compile(r"(\d+) (passed|failed|skipped|error|errors|deselected|xfailed|xpassed)")
summary = {}

def pytest_args(cmd):
    toks = shlex.split(cmd, posix=False)
    for i, t in enumerate(toks):
        if t.lower().strip('"').endswith(("pytest", "pytest.exe")) and (i == 0 or toks[i - 1] in {"-m"}):
            args = []
            for a in toks[i + 1:]:
                if a in {"&&", ";", "|"}:
                    break
                args.append(a)
            return args
    return None

for st in manifest["stages"]:
    sid = st["id"]
    if only and sid not in only:
        continue
    rec = {"commands": []}
    for c in st["required_commands"]:
        cmd = c["allowed_commands"][0]
        args = pytest_args(cmd)
        if not args or not any(a.endswith(".py") for a in args):
            rec["commands"].append({"id": c["id"], "decision": "NOT_RUN", "reason": "not a stage pytest suite"})
            continue
        args = [a for a in args if a not in {"-q", "-p"} and a != "no:cacheprovider"]
        t0 = time.time()
        p = subprocess.run([sys.executable, str(RUNNER), *args, "-q", "-p", "no:cacheprovider", "--tb=line"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = OUT / f"{c['id']}.log"
        log.write_text(p.stdout + p.stderr, encoding="utf-8")
        tail = [l for l in (p.stdout + p.stderr).strip().splitlines() if COUNT.search(l)]
        counts = {k: int(n) for n, k in COUNT.findall(tail[-1])} if tail else {}
        rec["commands"].append({"id": c["id"], "exit": p.returncode, "counts": counts,
                                "seconds": round(time.time() - t0, 1), "log": str(log.relative_to(HAND)),
                                "decision": "PASS" if p.returncode == 0 else "FAIL"})
        print(sid, c["id"], p.returncode, counts, flush=True)
    summary[sid] = rec
    (OUT / "stage-audit-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
