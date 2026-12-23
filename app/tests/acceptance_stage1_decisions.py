"""Does skipping frames change who gets swapped? (V5 P8C)

Renders the same clips through the shipping batch pipeline with the Stage 1 pre-scan off (every frame detected) and on
(NVDEC, then cv2) and compares, frame by frame before encoding, which frames the swap changed. A frame changed without
the scan and not with it is a missed target. Clips: short appearances from acceptance_stage1_recall.py, and scenes of
acceptance_challenge_matrix.py. The output holds counts only: no image, embedding, name or path.

  python tests/acceptance_stage1_decisions.py --out <folder> --facesets A.fsz3d B.fsz3d [--clips "short;away"]   (from app/)
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance_applied_source as T  # noqa: E402
import acceptance_challenge_matrix as C  # noqa: E402
import acceptance_stage1_recall as R  # noqa: E402

ARMS = {'every frame': (False, '1'), 'scan, nvdec': (True, '1'), 'scan, cv2': (True, '0')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--facesets', nargs=2, required=True)
    ap.add_argument('--clips', default='short;away;crossing;vfr cut')
    args = ap.parse_args()
    app = T.start_app(args.out, args.facesets)
    import roop.globals as g
    bad = False
    for name in args.clips.split(';'):
        folder = os.path.join(args.out, name.replace(' ', '_'))
        os.makedirs(folder, exist_ok=True)
        clip = os.path.join(folder, 'in.mp4')
        if name == 'short':
            shots, (selected, order) = R.plan()[::7], C.ONLY_A
            R.make(clip, shots, T.VIEWS['A'])
        else:
            frames, (selected, order), override, _ = C.SCENES[name]
            for key, value in {**C.BASE, 'visible': lambda w, i: True, 'dress': lambda f, i: f, **override, 'N': frames}.items():
                setattr(T, key, value)
            T.make_clip(clip)
            if name == 'vfr cut':
                C.make_uneven(clip)
        done = {}
        for arm, (scan, hw) in ARMS.items():
            g.sparse_auto_range, os.environ['ROOP_HW_IO'], changed = scan, hw, {}

            def watch(index, plate, result):
                if (plate != result).any():
                    changed[index] = hashlib.sha256(result.tobytes()).hexdigest()
                else:
                    changed.pop(index, None)
            t = time.perf_counter()
            out, _ = T.render(app, clip, os.path.join(folder, arm.replace(', ', '_').replace(' ', '_')), selected, order, watch)
            done[arm] = changed
            base = done['every frame']
            missed = sorted(set(base) - set(changed))
            bad |= bool(missed)
            print('RESULT', json.dumps({
                'clip': name, 'arm': arm, 'frames_out': sum(1 for _ in T.frames_of(out)), 'changed': len(changed),
                'missed': len(missed), 'missed_frames': missed[:20], 'added': sorted(set(changed) - set(base))[:20],
                'same_pixels': sum(changed[i] == base[i] for i in set(base) & set(changed)),
                'wall_s': round(time.perf_counter() - t, 1)}), flush=True)
    return int(bad)


if __name__ == '__main__':
    sys.exit(main())
