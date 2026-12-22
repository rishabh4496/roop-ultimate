"""P5F: the V5 playbook's independent UI oracle, run against the engine code that must agree with the screen.

The expected values come from the definitions (edge coordinates), not from the code under test. L0/L1.
In/Out ranges: test_target_in_out_frames.py. Snapshot order: test_p5a_snapshot_seq.py."""
import os
import sys
import types
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import face_util                                        # noqa: E402

W, H = 100, 50


def edge_cw(x, y):
    """A clockwise quarter turn of a W x H picture in edge coordinates."""
    return H - y, x


class Rotation(unittest.TestCase):
    def test_a_box_uses_edges_and_a_point_uses_pixel_indexes(self):
        # Edges: the box (20, 10, 30, 25) turns to (H-25, 20, H-10, 30). Index centres differ from edges by half a pixel each side.
        x0, y1 = edge_cw(20, 10)[0], edge_cw(30, 10)[1]
        turned_box = [edge_cw(20, 25)[0], edge_cw(20, 25)[1], x0, y1]
        self.assertEqual(turned_box, [25, 20, 40, 30])
        point = np.array([[27.0, 40.0]])
        tx, ty = edge_cw(27.0 + 0.5, 40.0 + 0.5)
        face = types.SimpleNamespace(bbox=np.array(turned_box, float), kps=np.array([[tx - 0.5, ty - 0.5]]))
        turn = next(k for k, v in face_util._TURN_DEGREES.items() if v == 90)
        face_util._unrotate_face_coords(face, W, H, turn)
        np.testing.assert_allclose(face.bbox, [20, 10, 30, 25])
        np.testing.assert_allclose(face.kps, point)

    def test_a_marked_pixel_comes_back_to_where_it_was_drawn(self):
        for degrees, code in ((90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            plate = np.zeros((H, W), np.uint8)
            plate[40, 27] = 255
            y, x = np.argwhere(cv2.rotate(plate, code))[0]
            got = face_util._inverse_rotate_point_array(np.array([[x, y]], float), W, H, degrees)
            np.testing.assert_allclose(got, [[27, 40]], err_msg=str(degrees))


if __name__ == "__main__":
    unittest.main()
