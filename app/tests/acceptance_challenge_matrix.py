"""The combined route (detect, own, swap, composite, smooth, encode) on hard drawn scenes, counted per stratum (V5 P4C).

Every scene is rendered through the shipping batch pipeline and judged from the decoded output by the known drawing,
as in acceptance_applied_source.py. The output holds counts and digests only: no image, embedding, name or path.
A drawn person has no depth, so real yaw, pitch, hair and skin are not covered. `--facesets A.fsz3d B.fsz3d` uses the
reference photos of two local facesets instead (see acceptance_applied_source.py for who may be used) and adds turned
heads. Photos do not talk, so that scene is drawn only. Hands are always drawn, whoever is behind them.

  python tests/acceptance_challenge_matrix.py --out <folder> [--scenes "rolls;crossing"] [--json <file>]
                                              [--facesets A.fsz3d B.fsz3d]                                  (from app/)
"""
import argparse
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance_applied_source as T  # noqa: E402

W, H = T.W, T.H
BASE = {k: getattr(T, k) for k in ('N', 'place', 'look', 'dress', 'visible')}
BOTH = ([0, 1], ('source_0', 'source_1'))
ONLY_A = ([0], ('source_0', 'source_1'))
OPENED = set()


@functools.lru_cache(maxsize=400)
def drawn(name, **change):
    return T.person(name, **change)


def skin():
    """A's skin colour: the middle of the face."""
    return np.median(T.person_cache['A'][0][200:330, 200:310], axis=(0, 1)).astype(np.float32)


def still(x, y=370, scale=1.0, roll=0.0):
    return float(x), float(y), float(scale), float(roll)


# ── scenes: place(who, frame) -> centre x, y, scale, roll, or None ───────────────────────────────────────────────
def rolls(who, i):
    if who == 'A':
        return still(300, roll=(i * 3) % 360)                       # one full turn, 3 degrees a frame
    if who == 'B':
        return still(980, roll=(i // 30) * 90)                      # 0, 90, 180, 270


def views(who, i):
    if who == 'A':
        return still(330, scale=(.3, 1, 1, 1, 1.6)[i // 30])
    if who == 'B':
        return still((960, 960, 960, 1262, 1010)[i // 30] + i % 30 * .5)


def views_dress(frame, i):
    if i // 30 == 1:
        dark = frame * np.float32(.3) + np.random.default_rng(i).normal(0, 3, frame.shape).astype(np.float32)
        return np.clip(dark, 0, 255).astype(np.uint8)
    if i // 30 == 2:
        kernel = np.zeros((13, 13), np.float32)
        kernel[6] = 1 / 13
        return cv2.filter2D(frame, -1, kernel)
    return frame


AWAY = range(30, 60)


def away_look(who, i):
    if who == 'A' and i in AWAY:                                    # the back of the head: hair, no features
        _, alpha = T.person_cache['A']
        yy, xx = np.mgrid[:512, :512]
        shade = 1 - .3 * (((xx - 256) / 150) ** 2 + ((yy - 250) / 215) ** 2)[..., None].clip(0, 1)
        return (np.float32((55, 60, 70)) * shade).astype(np.uint8), alpha
    return BASE['look'](who, i)


def away_dress(frame, i):
    cv2.circle(frame, (760, 250), 90, (225, 228, 230), -1, cv2.LINE_AA)      # a wall clock and a socket: round, "eyed"
    cv2.circle(frame, (760, 250), 90, (60, 60, 60), 6, cv2.LINE_AA)
    cv2.line(frame, (760, 250), (760, 190), (30, 30, 30), 6, cv2.LINE_AA)
    cv2.line(frame, (760, 250), (802, 262), (30, 30, 30), 6, cv2.LINE_AA)
    cv2.rectangle(frame, (980, 420), (1080, 540), (235, 235, 235), -1)
    for x in (1010, 1050):
        cv2.circle(frame, (x, 465), 8, (40, 40, 40), -1, cv2.LINE_AA)
    cv2.line(frame, (1010, 510), (1050, 510), (40, 40, 40), 5, cv2.LINE_AA)
    return frame


def crossing(who, i):
    t = np.clip((i - 10) / 70, 0, 1)
    if who == 'A':
        return still(290 + 695 * t)
    if who == 'B':
        return still(985 - 695 * t, 385)                            # drawn after A, so B passes in front


def crossing_visible(who, i):
    if who == 'B':
        return True
    a, b = T.warp('A', i)[1] > 128, T.warp('B', i)[1] > 128
    return bool((a & b).sum() < .25 * a.sum())


def twin(who, i):
    if who == 'B':
        return still(1050)
    return still((260 if who == 'A' else 650) + 20 * np.sin(i / 12))


TWIN = dict(lip=(70, 90, 190), iris=(90, 120, 60), nose=(76, 21))


def twin_look(who, i):
    return drawn('A', **TWIN) if who == 'stranger' and not T.VIEWS else BASE['look'](who, i)


def hand_mask(i):
    """A skin-coloured hand and forearm that comes up over A's mouth and cheek and leaves again."""
    lift = np.clip(min(i - 15, 85 - i) / 15, 0, 1)
    x, y = 330, int(760 - 290 * lift)
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (x, y), (62, 48), 0, 0, 360, 255, -1, cv2.LINE_AA)
    for k in range(4):
        cv2.line(mask, (x - 42 + k * 28, y - 20), (x - 48 + k * 32, y - 88), 255, 22, cv2.LINE_AA)
    cv2.line(mask, (x + 10, y + 30), (x + 60, H + 40), 255, 74, cv2.LINE_AA)
    return mask


def hand_dress(frame, i):
    mask = hand_mask(i)
    a = mask[..., None] / np.float32(255)
    shade = cv2.GaussianBlur(mask, (0, 0), 7)[..., None] / np.float32(255)
    colour = skin() * (.72 + .22 * shade)
    return np.clip(frame * (1 - a) + colour * a, 0, 255).astype(np.uint8)


def side_by_side(who, i):
    return {'A': still(300), 'B': still(980)}.get(who)


TURN = (2, 1, 0, 1, 2, 3, 4, 3)          # front, half, profile, half, front, half, profile, half


def turn_look(who, i):
    return T.VIEWS[who][TURN[i // 15 if who == 'A' else (i // 15 + 4) % 8]]


def talk(i):
    """Mouth half height and eye openness of A on frame i."""
    return int(round(13 + 13 * np.sin(2 * np.pi * i / 30 - np.pi / 2))), 0.12 if i % 40 in (18, 19, 20, 21) else 1.0


def talk_look(who, i):
    if who == 'A':
        mouth, eye = talk(i)
        w, h = T.PEOPLE['A']['es']
        lip = T.PEOPLE['A']['lw']
        return drawn('A', mouth_open=mouth, es=(w, max(2, int(round(h * eye)))), lw=(lip[0], max(lip[1], mouth + 8)))
    return BASE['look'](who, i)


def cut(who, i):
    left = (who == 'A') == (i < 60)
    return still(300 if left else 980, 370 if i < 60 else 395) if who in 'AB' else None


SCENES = {
    'turns': (120, BOTH, dict(place=side_by_side, look=turn_look), [
        (f'{label} view', who, k * 15, k * 15 + 15) for who in 'AB'
        for k, label in enumerate(('front', 'half', 'profile', 'half') * 2)]),
    # name: (frames, selection, overrides, bands of (stratum, person, first, last+1))
    'rolls': (120, BOTH, dict(place=rolls), [
        ('fast full turn, 3 degrees a frame', 'A', 0, 120), ('roll 0', 'B', 0, 30), ('roll 90', 'B', 30, 60),
        ('roll 180', 'B', 60, 90), ('roll 270', 'B', 90, 120)]),
    'views': (150, BOTH, dict(place=views, dress=views_dress), [
        ('tiny', 'A', 0, 30), ('low light', 'A', 30, 60), ('low light', 'B', 30, 60),
        ('motion blur', 'A', 60, 90), ('motion blur', 'B', 60, 90), ('half out of the frame', 'B', 90, 120),
        ('large', 'A', 120, 150)]),
    'away': (90, ONLY_A, dict(place=lambda w, i: still(300) if w == 'A' else None, look=away_look, dress=away_dress,
                              visible=lambda w, i: i not in AWAY), [
        ('before turning away', 'A', 0, 30), ('after turning back', 'A', 60, 90)]),
    'crossing': (90, BOTH, dict(place=crossing, visible=crossing_visible), [
        ('crossing, behind', 'A', 0, 90), ('crossing, in front', 'B', 0, 90)]),
    'twin': (90, ONLY_A, dict(place=twin, look=twin_look), [('beside a near twin', 'A', 0, 90)]),
    'hand': (100, ONLY_A, dict(place=side_by_side, dress=hand_dress), [('hand over the mouth', 'A', 0, 100)]),
    'talk': (120, BOTH, dict(place=side_by_side, look=talk_look), [('talking and blinking', 'A', 0, 120)]),
    'vfr cut': (120, BOTH, dict(place=cut), [('uneven frame times and a cut', 'A', 0, 120),
                                             ('uneven frame times and a cut', 'B', 0, 120)]),
}


def times_of(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=pts_time', '-of', 'csv=p=0',
                          path], capture_output=True, text=True, check=True).stdout
    t = np.array([float(v.strip(',')) for v in out.split()])
    return t - t[0]


def make_uneven(clip):
    """Re-time the clip: 30 fps, a 0.4 s stall at frame 40, then 20 fps from frame 80."""
    even = clip + '.even.mp4'
    os.replace(clip, even)
    when = "(N+if(gte(N,40),11,0)+if(gte(N,80),(N-80)*0.5,0))/30/TB"
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', even, '-vf', f"settb=1/90000,setpts='{when}'", '-fps_mode', 'vfr',
                    '-c:v', 'libx264', '-qp', '0', '-preset', 'ultrafast', '-video_track_timescale', '90000', clip], check=True)
    os.remove(even)


def motion_kept(clip, output):
    """Does A's drawn mouth and eye movement survive the swap? Dark area of the mouth and contrast of the eyes, read at
    the known place in both files: correlation over the clip."""
    def read(path):
        mouth, eyes = [], []
        for i, frame in enumerate(T.frames_of(path)):
            grey = cv2.cvtColor(T.upright(frame, 'A', i), cv2.COLOR_BGR2GRAY).astype(np.float32)
            k, c = T.TILE / 512, T.TILE // 2
            eye, m = int(c - 22 * k), int(c + (36 + T.PEOPLE['A']['nose'][0]) * k)
            mouth.append(float((grey[m - 26:m + 27, c - 40:c + 41] < 70).mean()))
            side = int(T.PEOPLE['A']['ed'] * k)
            eyes.append(float(np.mean([grey[eye - 12:eye + 13, x - 24:x + 25].std() for x in (c - side, c + side)])))
        return mouth, eyes
    (m0, e0), (m1, e1) = read(clip), read(output)
    return {'mouth_correlation': round(float(np.corrcoef(m0, m1)[0, 1]), 3),
            'mouth_dark_share_source_output_max': [round(max(m0), 3), round(max(m1), 3)],
            'blink_correlation': round(float(np.corrcoef(e0, e1)[0, 1]), 3)}


def nearest(box, i):
    """Whose face the app's box is on: the closest person, if within reach of their head."""
    def away(who):
        x, y, scale, _ = T.place(who, i)
        return np.hypot((box[0] + box[2]) / 2 - x, (box[1] + box[3]) / 2 - y) / scale
    who = min((w for w in ('A', 'B', 'stranger') if T.present(w, i)), key=away)
    return who if away(who) < 80 else None


def band_counts(rows, ledger, order, stratum, who, first, last):
    """Outcomes of one person over one range of frames. `seen` is how often the app itself had a face there."""
    out = dict(stratum=stratum, person=who, frames=0, eligible=0, seen=0, right_source=0, painted_other_reading=0, missed=0,
               wrong_source=0, more_than_one_observation=0)
    reasons, missed = {}, []
    for r in rows:
        if r['who'] != who or not first <= r['frame'] < last:
            continue
        out['frames'] += 1
        here = [f for f in ledger.frames.get(r['frame'], ()) if f.box and nearest(f.box, r['frame']) == who]
        painted = T.painted(r)
        out['more_than_one_observation'] += sum(f.changed > 0 for f in here) > 1
        if not r['visible'] or not r['want']:
            continue
        out['eligible'] += 1
        out['seen'] += bool(here)
        if not painted:
            out['missed'] += 1
            missed.append(r['frame'])
            reason = here[0].reason if here else 'no face found there'
            reasons[reason] = reasons.get(reason, 0) + 1
        elif r['looks_like'] == r['want']:
            out['right_source'] += 1
        elif any(f.changed > 0 and f.source is not None and order[f.source] != r['want'] for f in here):
            out['wrong_source'] += 1                                # whatever else the face reads as
        elif r['looks_like'] and r['looks_like'].startswith('source'):
            out['wrong_source'] += 1
        else:
            out['painted_other_reading'] += 1
    out['missed_frames'], out['missed_reasons'] = missed, reasons
    return out


def merged(bands):
    """Bands of the same person and stratum, added up."""
    total = {}
    for b in bands:
        seen = total.setdefault((b['stratum'], b['person']), b)
        if seen is not b:
            for key, value in b.items():
                if key == 'missed_reasons':
                    for reason, n in value.items():
                        seen[key][reason] = seen[key].get(reason, 0) + n
                elif not isinstance(value, str):
                    seen[key] += value
    return list(total.values())


def run_scene(app, name, out_dir):
    frames, (selected, order), override, bands = SCENES[name]
    for key, value in {**BASE, 'visible': lambda w, i: True, 'dress': lambda f, i: f, **override, 'N': frames}.items():
        setattr(T, key, value)
    known = dict(app['known'])
    if name == 'twin' and not T.VIEWS:
        from roop.face_util import get_all_faces
        known['stranger'] = T.unit(get_all_faces(drawn('A', **TWIN)[0].copy())[0].embedding)
    folder = os.path.join(out_dir, name.replace(' ', '_'))
    os.makedirs(folder, exist_ok=True)
    clip = os.path.join(folder, 'in.mp4')
    T.make_clip(clip)
    if name == 'vfr cut':
        make_uneven(clip)
    exact, extra = {}, {'invented_frames': 0}
    hands = {}
    seen_frames = set()

    def watch(index, plate, result):
        seen_frames.add(index)
        for who in ('A', 'B', 'stranger'):
            if T.present(who, index):
                mask = T.core_mask(who, index)
                exact[index, who] = bool(np.array_equal(result[mask], plate[mask]))
        if name == 'away' and index in AWAY:
            extra['invented_frames'] += not np.array_equal(result, plate)
        if name == 'hand':
            hand = cv2.erode(hand_mask(index), np.ones((7, 7), np.uint8)) > 250
            hand &= T.core_mask('A', index)
            hands[index] = int(hand.sum()), int((result[hand] != plate[hand]).any(axis=1).sum())      # a frame can be redone

    output, kept = T.render(app, clip, os.path.join(folder, 'out'), selected, order, watch)
    count, rows = T.judge(clip, output, selected, order, known, exact)
    with open(os.path.join(folder, 'rows.json'), 'w', encoding='utf-8') as fh:
        json.dump(rows, fh)
    others = [r for r in rows if not r['want']]
    record = T.summarise(name, count, rows, kept['ledger'])
    result = {
        'scene': name, 'clip_sha256': digest(clip), 'frames_in': frames, 'frames_out': count,
        'selected': ['AB'[k] for k in selected], 'bands': merged(band_counts(rows, kept['ledger'], order, *b) for b in bands),
        'unselected_faces': len(others), 'unselected_changed_before_encoding': sum(r['exact'] is not True for r in others),
        'record_disagrees': len(record['record_disagrees']), 'app_outcome': kept['report']['outcome'],
        'wrong_source_any_frame': record['wrong_source'], 'frames_out_of_place': len(T.out_of_place(clip, output)),
        'unselected_worst_change_after_encoding': record['unselected_worst_change_after_encoding'],
    }
    if name == 'away':
        result['hidden_frames'] = len(AWAY)
        result['hidden_frames_changed'] = max(extra['invented_frames'], sum(
            r['mad'] > r['noise'] + T.ENCODING_LOSS for r in rows if not r['visible']))
    if name == 'hand':
        result['hand_px'], result['hand_changed_px'] = (sum(v) for v in zip(*hands.values()))
    if name == 'talk':
        result['motion'] = motion_kept(clip, output)
    if name == 'vfr cut':
        a, b = times_of(clip), times_of(output)
        result['worst_time_error_ms'] = round(float(np.abs(a - b).max()) * 1000, 2) if len(a) == len(b) else None
    return result


def hard_failures(r):
    """What no average can excuse."""
    if 'error' in r:
        return [r['error']]
    found = []
    if r['frames_out'] != r['frames_in']:
        found.append('frame count')
    if r['frames_out_of_place']:
        found.append('frames repeated or dropped')
    if 2 * sum(b['right_source'] for b in r['bands']) < sum(b['eligible'] for b in r['bands']):
        found.append('most visible faces not swapped')
    if r['wrong_source_any_frame'] or any(b['wrong_source'] for b in r['bands']):
        found.append('wrong source')
    if any(b['more_than_one_observation'] for b in r['bands']):
        found.append('one face painted twice')
    if r['unselected_changed_before_encoding'] or (r['unselected_worst_change_after_encoding'] or 0) > T.ENCODING_LOSS:
        found.append('unselected face changed')
    if r['record_disagrees']:
        found.append('record disagrees with the pixels')
    if r.get('hidden_frames_changed'):
        found.append('painted with no face visible')
    if 'worst_time_error_ms' in r and (r['worst_time_error_ms'] is None or r['worst_time_error_ms'] > 1):
        found.append('frame times')
    return found


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def note_open(event, args):
    if event == 'open' and args and isinstance(args[0], str) and args[0].lower().endswith(('.onnx', '.pth', '.pt', '.safetensors')):
        OPENED.add(os.path.abspath(args[0]))


CODE = {}           # digests of the locked files as this run loaded them


def lock_tool():
    path = os.path.join(os.path.dirname(T.APP), 'scripts', 'verification', 'make_quality_lock.py')
    spec = importlib.util.spec_from_file_location('make_quality_lock', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--json', default='')
    ap.add_argument('--facesets', nargs=2, default=(), metavar=('A', 'B'))
    args = ap.parse_args()
    sys.addaudithook(note_open)
    CODE.update(lock_tool().locked_digests(os.path.dirname(T.APP)))
    out_dir = os.path.abspath(args.out)
    target = os.path.abspath(args.json or os.path.join(out_dir, 'matrix.json'))
    app = T.start_app(out_dir, args.facesets)
    scenes = [s for s in SCENES if s != ('talk' if T.VIEWS else 'turns')]
    results = []
    for name in [s.strip() for s in args.scenes.split(';') if s.strip()] or scenes:
        try:
            results.append(run_scene(app, name, out_dir))
        except (RuntimeError, ValueError) as exc:                   # ValueError: the output has another frame count
            results.append({'scene': name, 'error': str(exc)})
        results[-1]['hard_failures'] = hard_failures(results[-1])
        print('SCENE', json.dumps(results[-1]), flush=True)
    models = os.path.join(T.APP, 'models')
    setup = app['setup']
    with open(target, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump({
            'people': 'photos of two local facesets' if T.VIEWS else 'drawn', 'gpu': setup.gpu_name, 'settings': setup.signature,
            'models': {os.path.relpath(p, models).replace(os.sep, '/'): digest(p) for p in sorted(OPENED)
                       if p.startswith(models + os.sep) and 'trt_cache' not in p and os.path.isfile(p)},
            'code': CODE, 'scenes': results}, fh, indent=1, sort_keys=True)
        fh.write('\n')
    bad = [r['scene'] for r in results if r['hard_failures']]
    print('CHALLENGE RESULTS', len(results), 'scenes, hard failures in', bad or 'none')
    return int(bool(bad))


if __name__ == '__main__':
    sys.exit(main())
