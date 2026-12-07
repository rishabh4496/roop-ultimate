"""Copy a .roop project into a fresh id restricted to [start, end). Touches only the copy."""
import copy, json, sys, time
from pathlib import Path

src, dst, start, end, out_dir, out_name, new_id = sys.argv[1:8]
start, end = int(start), int(end)
d = json.loads(Path(src).read_text(encoding="utf-8"))
item = copy.deepcopy(d)
item["id"] = new_id
item["name"] = f"perf_baseline_{start}_{end}"
item["timeline"]["frame_start"] = start
item["timeline"]["frame_end"] = end
item["automation"]["in_out"] = {"in": start, "out": end}
for k in ("keyframes", "fidelity_ramps", "mask_parameters"):
    assert not item["automation"].get(k), f"project has {k} automation"
item["checkpoint"] = {"manifest": "", "next_frame": start, "safe_frame": start, "segments": [],
                      "sequence": 0, "written_at": time.time()}
item["render"] = dict(item.get("render") or {}, directory=out_dir, filename=out_name)
# media paths: keep the absolute paths of the original (relative ones would resolve from the copy's folder)
for ref in [item["media"]["target"], *item["media"]["sources"]]:
    if ref.get("absolute_path"):
        ref["path"] = ref["absolute_path"]
        ref.pop("relative_path", None)
Path(dst).write_text(json.dumps(item, indent=2), encoding="utf-8")
s = item["settings"]
print("wrote", dst, "frames", start, end, "| detection", s.get("detection"), "| swap", s.get("swap_model"),
      "| enh", s.get("enhancer"), "| mask", s.get("mask_engine"), "| threads", s.get("max_threads"),
      "| codec", s.get("output_video_codec"), s.get("video_quality"))
