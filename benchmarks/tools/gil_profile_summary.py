"""gil_profile_summary.py prof.json <thread-substring>: GIL-held time charged to the innermost app file, grouped by subsystem.

prof.json is a py-spy speedscope recording taken with --gil --threads (only the thread holding the GIL is sampled), e.g.
  py-spy record -r 50 -f speedscope --threads --gil -p <render pid> -o prof.json
Run it on "stab_proc" for the Stage 3 workers. py-spy under-counts GIL time (4 pure-Python threads for 8 s read 4.9 s).
"""
import json, sys, collections
d = json.load(open(sys.argv[1], encoding="utf-8")); fr = d["shared"]["frames"]
GROUPS = [("masks + matte (XSeg, BiSeNet, occluder, face matte, composite, paste)",
           ("procmgr_masking", "face_matte", "Mask_RealityUX", "Mask_XSeg", "Mask_Occluder", "Mask_FaceParser", "mask_roi", "oral_cavity")),
          ("post-swap colour/detail chain (merger, LCT colour, grain, restorer bypass)",
           ("procmgr_merger", "procmgr_color", "grain_match", "smart_restorer_bypass", "enhance_blend", "procmgr_tiling")),
          ("temporal stabilisers (HF flow, bilateral, One-Euro mask/enhancer)",
           ("temporal_smoother", "one_euro")),
          ("identity checks (cosine distances, AdaFace wrapper)", ("utilities", "recognizer_adaface")),
          ("ProcessMgr orchestration (process_face / swap_faces / blocks)", ("ProcessMgr",)),
          ("alignment (estimate_norm, face_util)", ("face_util",))]
tot = 0.0; g = collections.Counter()
for p in d["profiles"]:
    if sys.argv[2] not in p["name"]:
        continue
    for st, w in zip(p["samples"], p["weights"]):
        tot += w
        name = "other"
        for i in reversed(st):
            fn = (fr[i].get("file") or "").replace(chr(92), "/")
            if "/roop/" in fn or "/processors/" in fn:
                base = fn.rsplit("/", 1)[-1][:-3]
                name = next((lab for lab, mods in GROUPS if base in mods), "other app code")
                break
        g[name] += w
print(f"workers GIL-held {tot:.1f}s")
for k, w in g.most_common():
    print(f"  {w:6.2f}s {100*w/tot:5.1f}%  {k}")
