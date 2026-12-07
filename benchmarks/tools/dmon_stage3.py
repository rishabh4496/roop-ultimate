"""dmon_stage3.py <run_dir>... : nvidia-smi dmon stats over the Stage 3 window (render.log '=== Stage 3/3' to S4 start)."""
import re, sys, os
for d in sys.argv[1:]:
    t3 = t4 = None
    for line in open(os.path.join(d, "render.log"), encoding="utf-8", errors="replace"):
        m = re.match(r"^(\d\d:\d\d:\d\d) ", line)
        if not m:
            continue
        if t3 is None and "=== Stage 3/3" in line:
            t3 = m.group(1)
        if t3 and t4 is None and "stage=S4(Finalize) state=RUNNING" in line:
            t4 = m.group(1)
    hdr = None
    rows = []
    for line in open(os.path.join(d, "gpu.log"), encoding="utf-8", errors="replace"):
        if line.startswith("#"):
            if hdr is None and "gpu" in line:
                hdr = line[1:].split()
            continue
        parts = line.split()
        if not hdr or len(parts) != len(hdr):
            continue
        r = dict(zip(hdr, parts))
        if t3 <= r["Time"] <= t4:
            rows.append(r)
    def col(k):
        return [float(r[k]) for r in rows if r.get(k, "-") not in ("-", "")]
    sm, fb, enc, dec = col("sm"), col("fb"), col("enc"), col("dec")
    print(f"{os.path.basename(d)}: {len(rows)} s | SM mean {sum(sm)/len(sm):.1f}% p90 {sorted(sm)[int(.9*len(sm))]:.0f}% | "
          f"VRAM peak {max(fb):.0f} MiB ({100*max(fb)/12282:.0f}% of 12282) | NVENC mean {sum(enc)/len(enc):.1f}% | NVDEC mean {sum(dec)/len(dec):.1f}%")
