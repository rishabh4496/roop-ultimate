"""People in front of a swapped face keep their own pixels (`roop/foreground_cutout.py`)."""
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from insightface.app.common import Face  # noqa: E402
from roop import foreground_cutout as fc  # noqa: E402
from roop.samurai_sentry import BYSTANDER, TARGET, TrackedFace, rle_encode  # noqa: E402

ANNA, BEN = np.eye(4, dtype=np.float32)[:2]
H, W = 720, 1280


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def face(tid, box, look):
    return Face(bbox=np.array(box, np.float32), kps=np.zeros((5, 2), np.float32), det_score=0.9, embedding=look,
                _track_id=tid)


def seen(person, role, box, sure=0.9, coasted=False):
    """SAM 2's answer on its own grid, half as large as the picture."""
    rle = None
    if box is not None:
        mask = np.zeros((H // 2, W // 2), bool)
        x0, y0, x1, y1 = (v // 2 for v in box)
        mask[y0:y1, x0:x1] = True
        rle = rle_encode(mask)
    return TrackedFace(0, person, role, None, np.array(box or (0, 0, 1, 1), float), sure, False, coasted, rle)


def hug(ben, anna=(400, 200, 540, 460), **more):
    faces = {f: [face(1, (400, 200, 600, 460), ANNA), face(2, (560, 200, 760, 460), BEN)] for f in range(10)}
    masks = {f: {1: seen(1, TARGET, anna), 2: seen(2, BYSTANDER, ben, **more)} for f in range(10)}
    n = fc.mark(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 10, masks, (H, W))
    return faces, n


def painted(faces):
    plate = np.full((H, W, 3), 50, np.uint8)
    out = np.full((H, W, 3), 200, np.uint8)                      # a swap that ran over everything
    fc.keep_in_front(out, plate, faces)
    return out


def test_the_person_in_front_is_untouched_and_the_edge_is_three_pixels_wide():
    faces, n = hug(ben=(540, 200, 760, 460))
    assert n == 10
    out = painted(faces[0])[330, :, 0].astype(int)
    assert (out[540:640] == 50).all()                            # every pixel of Ben that Anna's swap can reach
    assert (out[400:536] == 200).all()                           # Anna is swapped right up to him
    edge = out[536:540]
    assert (np.diff(edge) <= 0).all() and 1 <= np.count_nonzero((edge > 50) & (edge < 200)) <= 3


def test_nothing_is_stored_unless_the_other_face_lies_on_the_swap():
    for ben in ((1000, 200, 1200, 460), None):
        faces, n = hug(ben=ben)
        assert n == 0 and not any(fc.CUTOUT in x for some in faces.values() for x in some)
    faces, n = hug(ben=(540, 200, 760, 460), coasted=True)       # carried on, not seen
    assert n == 0


def test_a_bystander_mask_that_runs_over_the_swapped_face_gives_her_pixels_back():
    faces, n = hug(ben=(500, 200, 760, 460), anna=(400, 200, 560, 460))
    out = painted(faces[0])[330, :, 0]
    assert (out[400:556] == 200).all() and (out[560:640] == 50).all()


def test_only_the_swapped_face_carries_it_and_it_is_small():
    faces, _ = hug(ben=(540, 200, 760, 460))
    assert fc.CUTOUT in faces[0][0] and fc.CUTOUT not in faces[0][1]
    assert faces[0][0][fc.CUTOUT].dtype == np.uint32 and faces[0][0][fc.CUTOUT].nbytes < 4096


def test_faces_without_one_cost_nothing_and_change_nothing():
    out = np.full((H, W, 3), 200, np.uint8)
    assert fc.keep_in_front(out, np.zeros_like(out), [face(1, (400, 200, 600, 460), ANNA)]) == 0
    assert (out == 200).all()


@pytest.mark.parametrize("dtype,top", ((np.uint16, 60000), (np.float32, 0.9)))
def test_deep_colour_frames(dtype, top):
    faces, _ = hug(ben=(540, 200, 760, 460))
    plate, out = np.zeros((H, W, 3), dtype), np.full((H, W, 3), top, dtype)
    fc.keep_in_front(out, plate, faces[0])
    assert out.dtype == dtype and (out[330, 540:640] == 0).all() and (out[330, 400:536] == dtype(top)).all()
