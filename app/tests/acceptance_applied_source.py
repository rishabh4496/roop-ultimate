"""Which source ended up on which person, judged from the finished video (V5 P4B).

Renders one continuous clip of drawn people (nobody real) through the shipping batch pipeline, once per selection:
A only, B only, both, both with the sources exchanged, nobody. A stranger crosses, a board hides A for half a
second, B rolls to 90 degrees, A leaves through the frame edge. The verdict comes from the known positions, the
pixels and the recogniser run on the DECODED output; the app's own record is only compared with it afterwards.

Drawn faces prove routing, protection and bookkeeping. They say nothing about how a real face looks.

  python tests/acceptance_applied_source.py --out <folder> [--only "both;nobody"]      (from app/, needs the models)
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [APP, os.path.join(APP, 'tests')]

W, H, N, TILE = 1280, 720, 150, 400
BOARD = range(30, 45)
PEOPLE = {
    'A': dict(skin=(195, 224, 241), hair=(90, 125, 55), bt=15, tilt=-9, ed=71, es=(32, 9), iris=(120, 130, 155), nose=(76, 18), lip=(51, 101, 166), lw=(62, 9), head=(128, 197)),
    'B': dict(skin=(213, 222, 248), hair=(50, 54, 53), bt=10, tilt=3, ed=49, es=(33, 16), iris=(105, 130, 153), nose=(53, 24), lip=(90, 87, 134), lw=(35, 24), head=(146, 194)),
    'stranger': dict(skin=(93, 129, 174), hair=(84, 74, 112), bt=11, tilt=19, ed=80, es=(34, 11), iris=(138, 125, 111), nose=(44, 20), lip=(55, 56, 214), lw=(51, 13), head=(139, 185)),
    'source_0': dict(skin=(210, 223, 239), hair=(56, 72, 115), bt=7, tilt=-13, ed=48, es=(18, 15), iris=(154, 49, 50), nose=(57, 14), lip=(110, 114, 156), lw=(48, 10), head=(121, 190)),
    'source_1': dict(skin=(106, 132, 186), hair=(19, 85, 56), bt=9, tilt=4, ed=75, es=(34, 17), iris=(134, 141, 116), nose=(74, 27), lip=(113, 77, 175), lw=(53, 26), head=(114, 183)),
}
SCENARIOS = {       # selected people, sources in rank order
    'A only': ([0], ('source_0', 'source_1')),
    'B only': ([1], ('source_0', 'source_1')),
    'both': ([0, 1], ('source_0', 'source_1')),
    'both, sources exchanged': ([0, 1], ('source_1', 'source_0')),
    'nobody': ([], ('source_0', 'source_1')),
}


def person(name, size=512):
    """(BGR image, alpha) of one drawn person."""
    p = PEOPLE[name]
    c, (hw, hh) = size // 2, p['head']
    img = np.full((size, size, 3), (210, 220, 230), np.float32)
    alpha = np.zeros((size, size), np.uint8)

    def ellipse(at, axes, colour, angle=0, start=0, end=360):
        cv2.ellipse(img, at, axes, angle, start, end, tuple(float(v) for v in colour), -1, cv2.LINE_AA)

    cv2.ellipse(alpha, (c, c - 18), (hw + 16, hh + 14), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.ellipse(alpha, (c, c + 8), (hw, hh), 0, 0, 360, 255, -1, cv2.LINE_AA)
    ellipse((c, c - 18), (hw + 16, hh + 14), p['hair'])
    ellipse((c, c + 8), (hw, hh), p['skin'])
    yy, xx = np.mgrid[:size, :size]
    r = ((xx - c) / hw) ** 2 + ((yy - c - 8) / hh) ** 2
    img *= np.where(r < 1, 1 - 0.28 * np.clip(r, 0, 1) ** 2 - 0.05 * (xx - c) / hw, 1.0)[..., None].astype(np.float32)
    eye_y, (ew, eh) = c - 22, p['es']
    skin = np.float32(p['skin'])
    for side in (-1, 1):
        x = c + side * p['ed']
        ellipse((x, eye_y), (ew + 7, eh + 8), skin * .82)
        ellipse((x, eye_y), (ew, eh), (238, 240, 242))
        ellipse((x, eye_y), (eh - 1, eh - 1), p['iris'])
        ellipse((x, eye_y), (max(4, eh // 2),) * 2, (12, 12, 12))
        cv2.circle(img, (x - 4, eye_y - 4), 3, (255, 255, 255), -1, cv2.LINE_AA)
        ellipse((x, eye_y - eh - 20), (34, p['bt']), p['hair'], -side * p['tilt'], 180, 360)
    length, width = p['nose']
    cv2.line(img, (c - 3, eye_y + 10), (c - 5, eye_y + length), tuple(float(v) * .72 for v in skin), 4, cv2.LINE_AA)
    ellipse((c, eye_y + length), (width, 10), skin * .9)
    for side in (-1, 1):
        ellipse((c + side * (width - 3), eye_y + length + 6), (5, 4), (40, 40, 50))
    mouth, (lw, lh) = eye_y + length + 58, p['lw']
    ellipse((c, mouth), (lw, lh), p['lip'])
    cv2.line(img, (c - lw + 3, mouth), (c + lw - 3, mouth), (35, 30, 70), 3, cv2.LINE_AA)
    grain = cv2.GaussianBlur(np.random.default_rng(len(name)).normal(0, 6, img.shape).astype(np.float32), (0, 0), 1.1)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.1) + grain, 0, 255).astype(np.uint8), alpha


def place(name, i):
    """Centre x, y, scale and roll (degrees) of a person on frame i, or None when absent."""
    sway = 24 * np.sin(2 * np.pi * i / 75)
    if name == 'A':
        return 290 + sway - max(0, i - 120) * 10, 380, 1.0, 0.0     # leaves through the left edge
    if name == 'B':
        return 985 - sway, 370, 1.0, float(np.clip((i - 85) * 3, 0, 90))
    if 50 <= i < 90:
        return 640, 90 + (i - 50) * 14, 0.65, 0.0


def warp(name, i, shape=(H, W)):
    x, y, scale, roll = place(name, i)
    img, alpha = person_cache[name]
    m = cv2.getRotationMatrix2D((256, 256), roll, scale * TILE / 512)
    m[:, 2] += (x - 256, y - 256)
    return (cv2.warpAffine(img, m, (shape[1], shape[0]), flags=cv2.INTER_AREA),
            cv2.warpAffine(alpha, m, (shape[1], shape[0]), flags=cv2.INTER_AREA))


person_cache = {}


def present(name, i):
    return place(name, i) is not None


def visible(name, i):
    """Enough of the face shows that it should be swapped."""
    return present(name, i) and not (name == 'A' and (i in BOARD or i >= 128))


def make_clip(path):
    yy = np.linspace(0, 1, H)[:, None, None]
    ground = (np.float32([150, 130, 110]) * (1 - yy) + np.float32([90, 100, 105]) * yy).repeat(W, 1)
    ground = ground + cv2.GaussianBlur(np.random.default_rng(3).normal(0, 9, (H, W, 3)).astype(np.float32), (0, 0), 1.3)
    enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30',
                            '-i', '-', '-c:v', 'libx264', '-qp', '0', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', path],
                           stdin=subprocess.PIPE)
    for i in range(N):
        frame = ground.copy()
        for name in ('A', 'B', 'stranger'):
            if present(name, i):
                img, alpha = warp(name, i)
                a = alpha[..., None] / np.float32(255)
                frame = frame * (1 - a) + img * a
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if i in BOARD:
            cv2.rectangle(frame, (60, 130), (520, 640), (92, 122, 96), -1)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('ffmpeg could not write the clip')


def core_mask(name, i):
    """Pixels that are surely this person: the head, 6 px in from its outline."""
    return cv2.erode(warp(name, i)[1], np.ones((13, 13), np.uint8)) > 250


def frames_of(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def judge(clip, output, selected, order, known, exact):
    """Per-frame verdicts from the decoded files alone."""
    from roop.face_util import get_all_faces
    want = {name: order[rank] for rank, name in enumerate('AB') if rank in selected}
    rows, count = [], 0
    for i, (src, out) in enumerate(zip(frames_of(clip), frames_of(output), strict=True)):
        count += 1
        diff = np.abs(src.astype(np.int16) - out.astype(np.int16)).mean(axis=2)
        noise = float(diff[:40].mean())                         # empty background: what the codec alone does
        for name in ('A', 'B', 'stranger'):
            if not present(name, i):
                continue
            mask = core_mask(name, i)
            if not mask.any():
                continue
            x, y = place(name, i)[:2]
            # Each person is read alone: a sideways neighbour sends the detector into its rotated passes, which
            # once changed the reading of an upright face whose pixels were the same.
            alone = cv2.copyMakeBorder(out, TILE, TILE, TILE, TILE, cv2.BORDER_REPLICATE)
            cx, cy = int(round(x)) + TILE, int(round(y)) + TILE
            alone = alone[cy - TILE // 2:cy + TILE // 2, cx - TILE // 2:cx + TILE // 2].copy()
            near = sorted((f for f in get_all_faces(alone) or []), key=lambda f: np.hypot(
                (f.bbox[0] + f.bbox[2] - TILE) / 2, (f.bbox[1] + f.bbox[3] - TILE) / 2))[:1]
            distance = {}
            if near and near[0].embedding is not None:
                e = unit(near[0].embedding)
                distance = {k: round(1 - float(e @ known[k]), 3) for k in ('source_0', 'source_1', name)}
            rows.append({'frame': i, 'who': name, 'want': want.get(name), 'visible': visible(name, i),
                         'mad': round(float(diff[mask].mean()), 3), 'noise': round(noise, 3), 'distance': distance,
                         'looks_like': min(distance, key=distance.get) if distance else None,
                         'exact': exact.get((i, name))})
    return count, rows


def summarise(name, count, rows, ledger):
    wanted = [r for r in rows if r['want'] and r['visible']]
    changed = [r for r in wanted if r['mad'] > r['noise'] + 1.0]
    named = [r for r in changed if r['looks_like']]
    right = [r for r in named if r['looks_like'] == r['want']]
    wrong = [r for r in named if r['looks_like'].startswith('source') and r['looks_like'] != r['want']]
    others = [r for r in rows if not r['want']]
    applied = {}
    for frame, faces in ledger.frames.items():
        for face in faces:
            if face.box:
                cx = (face.box[0] + face.box[2]) / 2
                who = min((p for p in ('A', 'B', 'stranger') if present(p, frame)), key=lambda p: np.hypot(
                    place(p, frame)[0] - cx, place(p, frame)[1] - (face.box[1] + face.box[3]) / 2))
                applied[frame, who] = applied.get((frame, who), False) or face.status.value == 'APPLIED_UNVERIFIED'
    disagree = [(r['frame'], r['who']) for r in rows if r['want'] and r['visible']
                and applied.get((r['frame'], r['who']), False) != (r['mad'] > r['noise'] + 1.0)]
    return {
        'scenario': name, 'frames_out': count, 'eligible': len(wanted), 'changed': len(changed),
        'recognised': len(named), 'right_source': len(right), 'wrong_source': len(wrong),
        'kept_own_identity': len(named) - len(right) - len(wrong),
        'mean_distance_to_wanted': round(float(np.mean([r['distance'][r['want']] for r in named])), 3) if named else None,
        'mean_distance_to_own': round(float(np.mean([r['distance'][r['who']] for r in named])), 3) if named else None,
        'missed_frames': [(r['frame'], r['who']) for r in wanted if r not in changed],
        'unselected_faces': len(others),
        'unselected_not_exact_before_encoding': sum(1 for r in others if r['exact'] is not True),
        'unselected_worst_change_after_encoding': max((round(r['mad'] - r['noise'], 2) for r in others), default=None),
        'record_disagrees': disagree,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    person_cache.update({name: person(name) for name in PEOPLE})
    for name in ('source_0', 'source_1'):
        cv2.imwrite(os.path.join(out_dir, name + '.png'), person_cache[name][0])
    clip = os.path.join(out_dir, 'clip.mp4')
    make_clip(clip)

    from roop.benchmark import regression as rb
    setup = rb.prepare_pipeline(None, os.path.join(out_dir, 'source_0.png'), print)
    import roop.globals as g
    from roop import ProcessMgr as pm
    from roop.core import batch_process_with_options
    from roop.face_util import get_all_faces
    from roop.ProcessEntry import ProcessEntry
    from roop.target_selection import normalize_target_selection
    facesets = {'source_0': setup.faceset, 'source_1': rb.load_source_faceset(os.path.join(out_dir, 'source_1.png'))}
    first = next(frames_of(clip))
    targets = sorted(get_all_faces(first.copy()), key=lambda f: f.bbox[0])
    if len(targets) != 2:
        raise SystemExit(f'BLOCKED: {len(targets)} faces found on the first frame, expected 2')
    known = {k: unit(fs.faces[0].embedding) for k, fs in facesets.items()}
    known.update({name: unit(face.embedding) for name, face in zip('AB', targets)})
    canvas = person_cache['stranger'][0]
    known['stranger'] = unit(get_all_faces(canvas.copy())[0].embedding)

    exact, original = {}, pm.ProcessMgr.swap_faces

    def watched(self, frame, temp_frame, *a, **kw):
        plate, index = frame.copy(), kw.get('frame_idx')
        count, result = original(self, frame, temp_frame, *a, **kw)
        if index is not None and not getattr(self._tls, 'stage_count_off', False):
            for who in ('A', 'B', 'stranger'):
                if present(who, index):
                    exact[index, who] = bool(np.array_equal(result[core_mask(who, index)], plate[core_mask(who, index)]))
        return count, result

    results = []
    wanted = [s.strip() for s in args.only.split(';') if s.strip()] or list(SCENARIOS)
    pm.ProcessMgr.swap_faces = watched
    try:
        for name in wanted:
            selected, order = SCENARIOS[name]
            exact.clear()
            folder = os.path.join(out_dir, name.replace(', ', '_').replace(' ', '_'))
            os.makedirs(folder, exist_ok=True)
            g.INPUT_FACESETS = [facesets[k] for k in order]
            g.TARGET_FACES, g.TARGET_FACE_GROUP, g.output_path = list(targets), [0, 1], folder
            setup.options.selected_index = selected[0] if selected else 0
            state = {'selection_mode': 'multi_person', 'person_ids': selected} if selected else {'selection_mode': 'none'}
            setup.options.selection_state = normalize_target_selection(state, person_count=2)
            before = set(os.listdir(folder))
            batch_process_with_options([ProcessEntry(clip, 0, 0, 30.0)], setup.options, None)
            made = [f for f in os.listdir(folder) if f.endswith('.mp4') and f not in before]
            if len(made) != 1:
                results.append({'scenario': name, 'error': f'{len(made)} output files'})
                continue
            output = os.path.join(folder, made[0])
            kept = g.last_face_ledgers[-1]
            count, rows = judge(clip, output, selected, order, known, exact)
            result = summarise(name, count, rows, kept['ledger'])
            result['output'], result['report'] = output, kept['report']
            results.append(result)
            with open(os.path.join(folder, 'rows.json'), 'w', encoding='utf-8') as fh:
                json.dump(rows, fh)
    finally:
        pm.ProcessMgr.swap_faces = original
    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(results, fh, indent=1)
    print('APPLIED-SOURCE RESULTS')
    failed = False
    for r in results:
        bad = ('error' in r or r['frames_out'] != N or r['wrong_source'] or r['unselected_not_exact_before_encoding']
               or r['record_disagrees'] or r['right_source'] != r['eligible'])
        failed = failed or bool(bad)
        print('FAIL' if bad else 'PASS', json.dumps(r))
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
