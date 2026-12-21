"""Run the P1B evidence commands and write validator-format logs (COMMAND/CWD/EXIT header, UTF-8 no BOM).
usage: run_final.py <worktree> <tag>"""
import subprocess, sys, re, hashlib, os
root, tag = sys.argv[1], sys.argv[2]
PY = r"G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe"
RUN = r"C:\Users\rishr\AppData\Local\Temp\claude\s\836750118310\scratchpad\run_pytest.py"
logs = os.path.join(root, "docs", "audits", "2027-v5", "evidence", "logs")
safe = ["app/tests/test_model_integrity.py", "app/tests/test_offline_operation.py", "app/tests/test_new_swap_models.py",
        "app/tests/test_model_registry_precision.py", "tests/test_stage2_model_lifecycle.py"]


def write(name, command, exit_code, body, env=None):
    text = f"COMMAND: {command}\nCWD: repo root\nEXIT={exit_code}\n"
    if env:
        text += f"ENV: {env}\n"
    text += body.replace("\r\n", "\n").rstrip("\n") + "\n"
    p = os.path.join(logs, name)
    open(p, "w", encoding="utf-8", newline="\n").write(text)
    print(name, exit_code, hashlib.sha256(open(p, "rb").read()).hexdigest())


def run(args):
    r = subprocess.run(args, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr)


code, out = run([PY, RUN, *safe, "-q", "-p", "no:cacheprovider"])
write(f"P1B-safe-acquisition-tests-final-{tag}.log", "python -m pytest " + " ".join(safe) + " -q", code, out,
      "app venv python 3.10.20 via run_pytest.py (numpy 1.26.4 asserted; Py3.10 site-packages appended, not prepended)")
code, out = run([PY, "-m", "compileall", "-q", "app/roop", "face_engine"])
write(f"P1B-compileall-final-{tag}.log", "python -m compileall -q app/roop face_engine", code, out)

g = subprocess.run(["git", "grep", "-l", "-E", "require_admitted|trt_quant|model_integrity|artifact_registry|strict_session|trt_session_builder|codeformer_w32|aux_canary|UltraMax",
                    "--", "app/tests/*.py", "tests/*.py", "face_engine/tests/*.py"], cwd=root, capture_output=True, text=True).stdout.split()
sup = sorted(f for f in g if os.path.basename(f).startswith("test_") and f != "tests/test_temporal_stabilizer.py" and f not in safe)
code, out = run([PY, RUN, *sup, "-q", "-ra", "-p", "no:cacheprovider", "--continue-on-collection-errors"])
write(f"P1B-supplemental-tests-final-{tag}.log", f"pytest ({len(sup)} P1B-adjacent test files, -q -ra --continue-on-collection-errors): " + " ".join(sup), code, out)
