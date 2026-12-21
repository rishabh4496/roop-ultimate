# V5_EXTRACT_AND_VERIFY
from pathlib import Path
import hashlib, re, subprocess, sys, tempfile

md = Path(sys.argv[1]).read_text(encoding="utf-8")
# Exclude the archival V4 material from executable discovery.
md = md.split("<!-- BEGIN_V4_ARCHIVAL_SOURCE -->", 1)[0]
markers = ("MATH", "LEDGER", "LICENSE", "QUALITY", "UI", "PERF")
fail = False
with tempfile.TemporaryDirectory(prefix="roop-v5-oracles-") as tmp:
    for name in markers:
        marker = f"V5_{name}_PY"
        pattern = r"(?ms)^\x60{3}python\n(# " + marker + r"\n.*?)^\x60{3}\s*$"
        m = re.search(pattern, md)
        if not m:
            # Quality reference marks the fenced block with a preceding HTML comment.
            pattern = r"(?ms)^<!-- " + marker + r" -->\s*\n\x60{3}python\n(.*?)^\x60{3}\s*$"
            m = re.search(pattern, md)
        if not m:
            print(marker, "MISSING", flush=True)
            fail = True
            continue
        source = m.group(1).encode("utf-8")
        p = Path(tmp) / f"test_{name.lower()}_reference.py"
        p.write_bytes(source)
        print(marker, "sha256", hashlib.sha256(source).hexdigest(), flush=True)
        compile_result = subprocess.run([sys.executable, "-m", "py_compile", str(p)])
        if compile_result.returncode:
            fail = True
            continue
        result = subprocess.run([sys.executable, str(p), "-v"])
        print(marker, "exit", result.returncode, flush=True)
        fail |= result.returncode != 0
raise SystemExit(1 if fail else 0)
