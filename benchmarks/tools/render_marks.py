"""render_marks.py <run_dir>... : stage wall times of a headless render from its render.log + t_launch/t_exit."""
import re, sys, os

MARKS = [("s0", "[Stage0] source"), ("s1", "=== Stage 1/3"), ("s2", "=== Stage 2/3"), ("s3", "=== Stage 3/3"),
         ("s4", "stage=S4(Finalize) state=RUNNING"), ("s4done", "stage=S4(Finalize) state=DONE")]
for d in sys.argv[1:]:
    t = {}
    last = 0.0
    for line in open(os.path.join(d, "render.log"), encoding="utf-8", errors="replace"):
        m = re.match(r"^\S+ \+\s*([0-9.]+) (.*)", line)
        if not m:
            continue
        last = float(m.group(1))
        for k, pat in MARKS:
            if k not in t and pat in m.group(2):
                t[k] = float(m.group(1))
    total = float(open(os.path.join(d, "t_exit")).read()) - float(open(os.path.join(d, "t_launch")).read())
    g = lambda k: t.get(k, float("nan"))
    print(f"{d}: startup {g('s0'):6.2f} | stage1 {g('s2')-g('s1'):6.2f} | stage2 {g('s3')-g('s2'):6.2f} | "
          f"stage3 {g('s4')-g('s3'):7.2f} | s4 {g('s4done')-g('s4'):5.2f} | teardown {last-g('s4done'):5.2f} | total {total:7.2f}")
