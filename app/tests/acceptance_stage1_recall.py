"""Does the Stage 1 pre-scan keep every frame that shows a face? (V5 P8C: eligible frames E must lie inside the active set A.)

Builds one clip of many shots, each holding ONE short, known appearance of a person (1-5 frames; anywhere in the shot, on
its first frame, or on the last frames before the cut; upright or turned; near or far; still and panning backgrounds) plus
shots with no face, then runs the shipping scan on it with the real detector and compares with the drawing.
The output holds counts only: no image, embedding, name or path. For real faces pass two local facesets
(see acceptance_applied_source.py for who may be used).

  python tests/acceptance_stage1_recall.py --out <folder> --facesets A.fsz3d B.fsz3d [--scan other_scan.py]   (from app/)
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance_applied_source as T  # noqa: E402

W, H, SHOT = T.W, T.H, 50


def plan():
    """[(kind, moving, first, length, view, roll, scale)] - one per shot; length 0 = nobody is in the shot."""
    rng = np.random.default_rng(8)
    shots = []
    for moving in (False, True):
        for n in range(20):
            length = (1, 1, 2, 3, 5)[n % 5]
            shots.append(('inside', moving, int(rng.integers(1, SHOT - length - 1)), length))
        shots += [('before cut', moving, SHOT - length, length) for length in (1, 2, 3, 4)]
        shots += [('first frame', moving, 0, 1)] * 2
        shots += [('nobody', moving, 0, 0)] * 6
    return [s + (n % 5, 90 * (n // 5 % 4), (1.0, .4)[n % 3 == 2]) for n, s in enumerate(shots)]


def backdrop(n):
    """A picture with structure at every size, twice as wide as the frame so that it can pan."""
    rng = np.random.default_rng(100 + n)
    img = np.full((H, 2 * W, 3), rng.integers(50, 180, 3), np.float32)
    for size, gain in ((8, 60), (40, 30), (200, 12)):
        noise = rng.normal(0, gain, (max(2, H * size // 720), 2 * W * size // 720, 3)).astype(np.float32)
        img += cv2.resize(noise, (2 * W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(12):
        x, y = int(rng.integers(0, 2 * W)), int(rng.integers(0, H))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 300)), y + int(rng.integers(30, 300))),
                      [int(v) for v in rng.integers(20, 235, 3)], -1)
    return np.clip(img, 0, 255)


def make(path, shots, views):
    enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30',
                            '-i', '-', '-c:v', 'libx264', '-crf', '17', '-preset', 'veryfast', '-g', '250', '-pix_fmt', 'yuv420p',
                            path], stdin=subprocess.PIPE)
    for n, (_, moving, first, length, view, roll, scale) in enumerate(shots):
        ground = backdrop(n)
        img, alpha = views[view]
        x, y = 300 + 130 * (n % 6), 260 + 40 * (n % 5)
        m = cv2.getRotationMatrix2D((256, 256), roll, scale * T.TILE / 512)
        m[:, 2] += (x - 256, y - 256)
        face = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_AREA)
        a = cv2.warpAffine(alpha, m, (W, H), flags=cv2.INTER_AREA)[..., None] / np.float32(255)
        for i in range(SHOT):
            left = i * 9 if moving else 0
            frame = ground[:, left:left + W]
            if first <= i < first + length:
                frame = frame * (1 - a) + face * a
            enc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('ffmpeg could not write the clip')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--facesets', nargs=2, required=True)
    ap.add_argument('--scan', action='append', default=[], help='another sparse_range_scan.py to measure beside the shipping one')
    args = ap.parse_args()
    app = T.start_app(args.out, args.facesets)
    import roop.globals as g
    from roop import face_util, interval_algebra, sparse_range_scan
    shots, clip = plan(), os.path.join(args.out, 'recall.mp4')
    make(clip, shots, T.VIEWS['A'])
    total, target = SHOT * len(shots), app['targets'][:1]
    drawn = [n * SHOT + i for n, s in enumerate(shots) for i in range(s[2], s[2] + s[3])]

    scans = {'shipping': sparse_range_scan}
    for path in args.scan:
        spec = importlib.util.spec_from_file_location('roop.other_scan', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        scans[os.path.basename(path)] = module
    distance = app['setup'].options.face_distance_threshold

    # Eligible: drawn, and the scan's own detector accepts that frame. A face it cannot see at all is not a scheduling miss.
    faces, cap = {}, cv2.VideoCapture(clip)
    for i in range(total):
        ok, frame = cap.read()
        if i in set(drawn):
            faces[i] = frame
    for mode, targets in (('any face', None), ('one person', target)):
        m = sparse_range_scan
        probe = m.FaceAnalyserProbe(m.det_score_floor(g.face_detector_threshold), m.unit_embeddings(targets or []),
                                    m.similarity_floor(1 - distance) if targets else None)
        probe.prepare()
        eligible = [i for i in drawn if probe.positive(faces[i])]
        for hw in ('1', '0'):
            os.environ['ROOP_HW_IO'] = hw
            for name, module in scans.items():
                passes, real = [0], face_util.detect_faces_for_prescan

                def counted(*a, **k):
                    passes[0] += 1
                    return real(*a, **k)
                face_util.detect_faces_for_prescan = counted
                t = time.perf_counter()
                try:
                    ranges, mask, stats = module.scan_active_ranges(clip, target_faces=targets, frame_end=total,
                                                                    swap_distance_threshold=distance)
                finally:
                    face_util.detect_faces_for_prescan = real
                active = [(a, b + 1) for a, b in ranges]
                _, missed = interval_algebra.coverage_gate(eligible, active)
                lost = {}
                for n, s in enumerate(shots):
                    mine = [i for i in eligible if i // SHOT == n]
                    if mine:
                        kind = f"{s[0]}, {'panning' if s[1] else 'still'}"
                        found, of = lost.get(kind, (0, 0))
                        lost[kind] = found + (not set(mine) & set(missed)), of + 1
                empty = [n for n, s in enumerate(shots) if not s[3]]
                print('RESULT', json.dumps({
                    'scan': name, 'mode': mode, 'decoder': stats.get('decode_backend'), 'result': stats['mode'],
                    'drawn': len(drawn), 'eligible': len(eligible), 'missed_frames': len(missed), 'appearances_kept': lost,
                    'out_of_range': sum(a < 0 or b > total for a, b in active), 'active': int(mask.sum()), 'total': total,
                    'empty_shots_skipped': f'{sum(not mask[n * SHOT:(n + 1) * SHOT].any() for n in empty)}/{len(empty)}',
                    'samples': stats.get('samples_done'), 'detector_passes': passes[0], 'scan_s': stats.get('elapsed_s'),
                    'wall_s': round(time.perf_counter() - t, 2)}), flush=True)


if __name__ == '__main__':
    main()
