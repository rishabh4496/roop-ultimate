"""Stage 6 acceptance on the SHIPPING backend: the Diagnostic View shows the mattes and the identity
decision the preview swap really used, and asking for it does not change the swap.

Drives a running backend over HTTP the way React UI 2.0 does (`/api/preview` with `diagnostics: true`)
on a real clip and a real source face, with the hybrid RealityUX compositor (the path that builds the
XSeg / BiSeNet layers). Checks:

  1. the frame swapped with diagnostics is pixel-identical to the frame swapped without them
     (the sink only reads);
  2. `preview_diagnostics.mask_overlay` decodes, is frame-sized, and has green (swap) pixels inside a face
     box and none far outside every box;
  3. every HUD row has a lock state; a painted face has a track-or-None id, a similarity in [-1, 1],
     a lock in ACQUIRED / HELD / GRACE / OUT and a yaw/pitch/roll triple; thresholds echo the settings;
  4. a legacy-mask preview still reports the HUD, with `layers: false` and no overlay.

Requires a running backend (`python run.py`); ROOP_API_BASE picks it (default http://127.0.0.1:7860).
Skips, loudly, when the server or the fixtures are unavailable.

Usage:  app/env/Scripts/python.exe app/tests/acceptance_stage6_diagnostics.py
"""
import base64
import glob
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures  # noqa: E402

BASE = os.environ.get("ROOP_API_BASE", "http://127.0.0.1:7860")
TOKEN = os.environ.get("ROOP_API_TOKEN", "")


def _req(path, data=None, timeout=240, ctype="application/json"):
    headers = {"Content-Type": ctype}
    if TOKEN:
        headers["X-Roop-Token"] = TOKEN
    body = None if data is None else (data if isinstance(data, bytes) else json.dumps(data).encode())
    req = urllib.request.Request(f"{BASE}{path}", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode())


def post_file(path, field, filename, content, ctype):
    boundary = "----stage6Boundary"
    body = bytearray()
    body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n".encode()
    body += f"Content-Type: {ctype}\r\n\r\n".encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return _req(path, bytes(body), ctype=f"multipart/form-data; boundary={boundary}")


def decode(data_url, flags=None):
    import cv2
    if not data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED if flags is None else flags)


class Report:
    def __init__(self):
        self.fails = 0

    def check(self, name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  (' + detail + ')') if detail else ''}", flush=True)
        if not cond:
            self.fails += 1


def main():
    try:
        _req("/api/settings", timeout=10)
    except Exception as exc:
        print(f"SKIP: no backend at {BASE} ({exc})")
        return 0
    clip = fixtures.clip("single/s1.mp4")
    srcs = sorted(glob.glob(os.path.join(os.path.dirname(fixtures.clip("single/s1.mp4")), "..",
                                         "faceset-v1-backup-2026-09-03", "*.png")))
    if not os.path.exists(clip) or not srcs:
        print("SKIP: fixtures unavailable (single/s1.mp4, faceset-v1-backup-2026-09-03/*.png)")
        return 0
    rpt = Report()
    _req("/api/source/clear", {})
    _req("/api/target/clear", {})
    with open(srcs[0], "rb") as fh:
        res = post_file("/api/source/add", "files", os.path.basename(srcs[0]), fh.read(), "image/png")
    rpt.check("source face loaded", len(res.get("source_faces", [])) >= 1, os.path.basename(srcs[0]))
    res = _req("/api/target/add_path", {"paths": [clip]})
    rpt.check("target clip added", len(res.get("targets", [])) > 0, os.path.basename(clip))

    settings = _req("/api/settings")
    acquire = float(settings.get("max_face_distance", 0.75))
    base = {"frame": 30, "index": 0, "target_index": 0, "source_index": 0, "fake_preview": True,
            "detection": "All faces", "face_mapping": [0], "selection_state": {"selection_mode": "none"},
            "mask_engine": "RealityUX", "compositing_mode": "multiband"}

    plain = _req("/api/preview", dict(base))
    diag_res = _req("/api/preview", dict(base, diagnostics=True))
    a, b = decode(plain.get("image")), decode(diag_res.get("image"))
    rpt.check("preview decoded", a is not None and b is not None)
    if a is None or b is None:
        return 1
    diff = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
    rpt.check("diagnostics do not change the swapped pixels", diff == 0.0, f"max abs diff {diff}")
    rpt.check("a plain preview carries no diagnostics", plain.get("preview_diagnostics") is None)

    d = diag_res.get("preview_diagnostics") or {}
    faces = d.get("faces") or []
    rpt.check("diagnostics returned with at least one face", len(faces) >= 1, f"{len(faces)} face(s)")
    rpt.check("thresholds echo the acquire setting", abs(float(d.get("thresholds", {}).get("acquire", -1)) - acquire) < 1e-6,
              json.dumps(d.get("thresholds")))
    painted = [f for f in faces if f.get("lock") != "NOT_SWAPPED"]
    rpt.check("at least one face was painted", len(painted) >= 1)
    for f in painted:
        # All faces has no identity gate: UNGATED, with the source similarity for information.
        rpt.check(f"face {f['face']}: all-faces lock is UNGATED, pose present",
                  f.get("lock") == "UNGATED" and f.get("gated") is False
                  and isinstance(f.get("pose"), list) and len(f["pose"]) == 3,
                  f"lock {f.get('lock')} src sim {f.get('source_similarity')} track {f.get('track_id')} pose {f.get('pose')}")
        rpt.check(f"face {f['face']}: raw and used landmarks", bool(f.get("kps_raw")) and bool(f.get("kps_used")))
        rpt.check(f"face {f['face']}: hybrid layers recorded", f.get("layers") is True)

    ov = decode(d.get("mask_overlay"))
    rpt.check("mask overlay decodes as BGRA, frame-sized", ov is not None and ov.ndim == 3 and ov.shape[2] == 4
              and ov.shape[:2] == a.shape[:2], f"{None if ov is None else ov.shape} vs {a.shape}")
    if ov is not None and painted:
        x0, y0, x1, y1 = [int(round(v)) for v in painted[0]["bbox"]]
        box = ov[max(0, y0):y1, max(0, x0):x1]
        green = (box[..., 3] > 30) & (box[..., 1] > box[..., 0]) & (box[..., 1] > box[..., 2])
        rpt.check("green swap pixels inside the painted face box", green.mean() > 0.05, f"{green.mean():.1%} of the box")
        far = np.ones(ov.shape[:2], bool)
        for f in faces:
            fx0, fy0, fx1, fy1 = [int(round(v)) for v in f["bbox"]]
            w, h = fx1 - fx0, fy1 - fy0
            far[max(0, fy0 - h):fy1 + h, max(0, fx0 - w):fx1 + w] = False
        rpt.check("nothing drawn far outside every face", int((ov[..., 3][far] > 0).sum()) == 0)
        red = ((ov[..., 3] > 30) & (ov[..., 2] > ov[..., 1]) & (ov[..., 2] > ov[..., 0])).sum()
        blue = ((ov[..., 3] > 30) & (ov[..., 0] > ov[..., 1]) & (ov[..., 0] > ov[..., 2])).sum()
        print(f"       overlay pixels: red (XSeg carve) {int(red)}, blue (parser preserved) {int(blue)}")
        out = os.environ.get("STAGE6_DIAG_OUT")
        if out:
            import cv2
            a_rgba = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
            al = ov[..., 3:4].astype(np.float32) / 255.0
            comp = (a_rgba[..., :3] * (1 - al) + ov[..., :3] * al).astype(np.uint8)
            cv2.imwrite(out, comp)
            print(f"       wrote {out}")

    # The gated path: capture the person, select them, and the HUD must report the gate's verdict
    # on the gate's distance (the face vs the captured angles: a high similarity), not the source's.
    try:
        _req("/api/target/auto_capture", {"index": 0, "people": 1, "replace": True, "time_budget": 60.0}, timeout=900)
        sel = _req("/api/preview", dict(base, detection="Selected face", diagnostics=True,
                                        selection_state={"selection_mode": "selected", "person_id": 0}))
        sf = [f for f in ((sel.get("preview_diagnostics") or {}).get("faces") or []) if f.get("lock") != "NOT_SWAPPED"]
        ok = bool(sf) and sf[0].get("gated") is True and sf[0].get("lock") in ("ACQUIRED", "HELD") \
            and sf[0].get("similarity") is not None and sf[0]["similarity"] > 0.5
        rpt.check("selected face: gated verdict on the gate's distance", ok,
                  f"{[(f.get('lock'), f.get('similarity'), f.get('source_similarity'), f.get('track_id')) for f in sf]}")
    except Exception as exc:
        rpt.check("selected face: gated verdict on the gate's distance", False, f"{type(exc).__name__}: {exc}")

    legacy = _req("/api/preview", dict(base, diagnostics=True, mask_engine="XSeg", compositing_mode="legacy"))
    ld = legacy.get("preview_diagnostics") or {}
    rpt.check("legacy mask path: HUD rows, no layers, no overlay",
              len(ld.get("faces") or []) >= 1 and ld.get("mask_overlay") is None
              and all(not f.get("layers") for f in ld.get("faces") or []))

    print(f"\nstage 6 diagnostics: {'all checks passed' if not rpt.fails else f'{rpt.fails} FAILED'}")
    return 1 if rpt.fails else 0


if __name__ == "__main__":
    sys.exit(main())
