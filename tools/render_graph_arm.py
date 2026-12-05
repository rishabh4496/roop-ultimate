"""One render arm in its own process: compare_enhancers_video.render on a chosen provider.

    app/env/Scripts/python.exe tools/render_graph_arm.py <provider> <clip> <frames> <enhancer> <swapper|config>         <threads> <out_dir> <json_out>

The mask comes from config.yaml (as tests/ab_enhancers_render.py maps it); ``config`` as the swapper takes
config.yaml's. The source faceset is ``ARM_SOURCE`` (default akansha). Used for
docs/perf/model_graph_2026-12-05/render/ (graphs pinned off with ROOP_ENHANCER_GRAPH=0 ROOP_MODEL_GRAPH=0 vs auto).
Read the swapped count and the "[Stage 3] retired" rate before any fps: a clip whose captured person is outside the
rendered frames swaps nothing and its "fps" is start-up alone.

The graph pins come from the environment (ROOP_ENHANCER_GRAPH / ROOP_MODEL_GRAPH), so each arm is
a fresh process with fresh processors. Prints and saves elapsed, fps, swapped count, and every
log line that names a CUDA capture or cuDNN failure.
"""
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout

APP = r"G:/pinokio/api/roop-ultimate/app"
sys.path[:0] = [APP, APP + "/tests", r"G:/pinokio/api/roop-ultimate/tools"]
os.chdir(APP)
provider, clip, frames, enhancer, swapper, threads, out_dir, json_out = sys.argv[1:9]

import angle_bench as ab  # noqa: E402
_orig = ab.init_pipeline
ab.init_pipeline = lambda _p, *a, **k: _orig(provider, *a, **k)
import compare_enhancers_video as C  # noqa: E402
import sample_bench as sb  # noqa: E402

orig = sb.run_swap
sb.run_swap = lambda *a, **kw: orig(*a, frames=int(frames), **kw)
buf = io.StringIO()
t0 = time.time()
err = None
try:
    with redirect_stdout(buf):
        from api import map_mask_engine
        from settings import Settings
        cfg = Settings('config.yaml')
        mask = map_mask_engine(cfg.mask_engine, getattr(cfg, 'clip_text', '')) or 'None'
        if swapper == 'config':
            swapper = cfg.swap_model
        path, elapsed = C.render(clip, os.environ.get('ARM_SOURCE', 'akansha'), enhancer, out_dir, swapper,
                                 mask, int(threads))
except Exception as exc:  # noqa: BLE001
    import traceback
    err = traceback.format_exc()
    path, elapsed = None, None
wall = time.time() - t0
text = re.sub(r'\x1b\[[0-9;]*m', '', buf.getvalue())
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, 'arm.log'), 'w', encoding='utf-8', errors='ignore').write(text)
bad = [ln for ln in text.splitlines() if re.search(
    r'stream is capturing|CUDNN_FE|CUDNN_BACKEND|cudaError|replay failed|capture failed|Traceback|'
    r'CUBLAS_STATUS|not permitted', ln)]
from ab_temporal_detection import SEEN_RE, SWAPPED_RE  # noqa: E402
sw, seen = SWAPPED_RE.search(text), SEEN_RE.search(text)
m = [(sw.group(1), sw.group(2), seen.group(1) if seen else None)] if sw else []
s3 = re.findall(r'\[Stage 3\] retired (\d+)/(\d+) frames \| ([\d.]+)', text)
graph = [ln for ln in text.splitlines() if 'CUDA graph' in ln or 'cuda_graph=' in ln]
res = {'provider': provider, 'enhancer': enhancer, 'swapper': swapper, 'frames': int(frames),
       'env': {k: v for k, v in os.environ.items() if k.startswith('ROOP_') and 'GRAPH' in k},
       'elapsed': elapsed, 'wall': round(wall, 1), 'fps': (round(int(frames) / elapsed, 2) if elapsed else None),
       'swapped': m[-1] if m else None, 'stage3': s3[-1] if s3 else None, 'output': path, 'bad_lines': bad[:40], 'graph_lines': graph[:40],
       'error': err}
json.dump(res, open(json_out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('graph_lines',)}, indent=1)[:3000])
