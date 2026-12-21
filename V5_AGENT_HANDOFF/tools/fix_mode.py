import importlib.util, json, sys
root = sys.argv[1]
spec = importlib.util.spec_from_file_location("v", root + "/scripts/verification/validate_v5_stage_ledger.py")
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
p = root + "/docs/audits/2027-v5/stage-ledger.json"
raw = open(p, "rb").read()
led = json.loads(raw.decode("utf-8"))
for r in led["deferred_worktree_paths"]:
    if r["path"] in sys.argv[2:]:
        r["worktree_state"] = v._worktree_path_state(root, r["path"])
        print(r["path"], r["worktree_state"]["mode"])
out = json.dumps(led, indent=2, ensure_ascii=False)
if b"\r\n" in raw:
    out = out.replace("\n", "\r\n")
if raw.endswith(b"\n"):
    out += "\r\n" if b"\r\n" in raw else "\n"
open(p, "wb").write(out.encode("utf-8"))
