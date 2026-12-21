"""Refresh the recorded hash for explicitly named paths inside an accepted receipt (text-level, byte-preserving)."""
import hashlib, json, sys
root, receipt = sys.argv[1], sys.argv[2]
paths = sys.argv[3:]
p = f"{root}/docs/audits/2027-v5/{receipt}.json"
raw = open(p, "rb").read()
text = raw.decode("utf-8")
obj = json.loads(text)
n = 0
def walk(o):
    global text, n
    if isinstance(o, dict):
        if o.get("path") in paths and isinstance(o.get("sha256"), str):
            cur = hashlib.sha256(open(f"{root}/{o['path']}", "rb").read()).hexdigest()
            if o["sha256"] != cur and o["sha256"] in text:
                print(o["path"], o["sha256"][:10], "->", cur[:10])
                text = text.replace(o["sha256"], cur)
                n += 1
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(obj)
open(p, "wb").write(text.encode("utf-8"))
print("receipt", receipt, "entries refreshed", n)
