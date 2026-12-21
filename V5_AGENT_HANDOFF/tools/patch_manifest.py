"""Add an INDEPENDENT-REVIEW contract to every stage lacking one; repoint P1E/P1G test paths. Idempotent."""
import hashlib, json, shutil, sys, io

root = sys.argv[1]
path = root + "/docs/audits/2027-v5/evidence/v5-stage-manifest.json"
raw = open(path, "rb").read()
text = raw.decode("utf-8")
m = json.loads(text)

# 1. Can we round-trip byte-exactly? (decides whether a structured dump is safe)
for kw in ({"indent": 2, "ensure_ascii": False}, {"indent": 2, "ensure_ascii": True}):
    for nl in ("\n", "\r\n"):
        for tail in ("", "\n", "\r\n"):
            cand = json.dumps(m, **kw).replace("\n", nl) + tail
            if cand.encode("utf-8") == raw:
                print("round-trip exact with", kw, repr(nl), repr(tail))
                fmt = (kw, nl, tail)
                break
        else:
            continue
        break
    else:
        continue
    break
else:
    sys.exit("manifest does not round-trip; refusing structured rewrite")

added = []
for s in m["stages"]:
    if any(c["evidence_kind"] == "review" for c in s["check_contracts"]):
        continue
    cid = f'{s["id"]}.INDEPENDENT-REVIEW'
    assert cid not in s["required_check_ids"]
    anchor = s["check_contracts"][0]["playbook_anchor"]
    s["required_check_ids"].append(cid)
    s["check_contracts"].append({
        "id": cid,
        "playbook_anchor": anchor,
        "evidence_kind": "review",
        "evidence_path": f"docs/audits/2027-v5/evidence/checks/{cid}.json",
        "required_command_ids": [],
        "allow_unverified": False,
    })
    added.append(s["id"])
    if "independent_review" not in s["required_gates"]:
        print("WARNING: stage", s["id"], "lacks independent_review gate:", s["required_gates"])

REPL = {
    "P1E": [("tests/test_v5_faceset_migration.py", "app/tests/test_p1e_migrate_facesets.py")],
    "P1G": [("tests/test_source_faceset_mapping.py", "app/tests/test_source_faceset_mapping.py"),
            ("tests/test_project_provider_identity.py", "app/tests/test_project_provider_identity.py"),
            ("tests/test_project_target_faces_serialization.py", "app/tests/test_project_target_faces_serialization.py")],
}
for s in m["stages"]:
    for old, new in REPL.get(s["id"], []):
        for rc in s["required_commands"]:
            rc["allowed_commands"] = [c.replace(" " + old, " " + new) for c in rc["allowed_commands"]]

kw, nl, tail = fmt
out = (json.dumps(m, **kw).replace("\n", nl) + tail).encode("utf-8")
open(path, "wb").write(out)
print("added review contracts to", len(added), added)
print("new sha256", hashlib.sha256(out).hexdigest())
