import os
import sys
import unittest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.observation_geometry import inverse_rotate_box, rotate_box, rotate_point, rotated_dimensions


class RotationGeometryTests(unittest.TestCase):
    def test_quarter_turn_dimensions_include_odd_rectangles(self):
        self.assertEqual(rotated_dimensions(7, 4, 90), (4, 7))
        self.assertEqual(rotated_dimensions(7, 4, 180), (7, 4))
        self.assertEqual(rotated_dimensions(7, 4, 270), (4, 7))

    def test_clockwise_box_is_exact_transform_of_all_four_half_open_corners(self):
        # Pixel-edge corners (1, 0), (4, 0), (1, 2), (4, 2) on a 7x4 frame.
        self.assertEqual(rotate_box((1, 0, 4, 2), 7, 4, 90), (2, 1, 4, 4))
        self.assertEqual(rotate_box((1, 0, 4, 2), 7, 4, 180), (3, 2, 6, 4))
        self.assertEqual(rotate_box((1, 0, 4, 2), 7, 4, 270), (0, 3, 2, 6))

    def test_pixel_centers_follow_p2a_formulas_at_all_four_corners(self):
        corners = ((0, 0), (6, 0), (0, 3), (6, 3))
        self.assertEqual([rotate_point(*p, 7, 4, 90) for p in corners],
                         [(3, 0), (3, 6), (0, 0), (0, 6)])
        self.assertEqual([rotate_point(*p, 7, 4, 180) for p in corners],
                         [(6, 3), (0, 3), (6, 0), (0, 0)])
        self.assertEqual([rotate_point(*p, 7, 4, 270) for p in corners],
                         [(0, 6), (0, 0), (3, 6), (3, 0)])

    def test_boxes_round_trip_in_each_rotation(self):
        for box in ((1, 0, 6, 4), (1.25, 0.5, 4.75, 2.25)):
            for degrees in (90, 180, 270):
                with self.subTest(box=box, degrees=degrees):
                    turned = rotate_box(box, 7, 4, degrees)
                    self.assertEqual(inverse_rotate_box(turned, 7, 4, degrees), box)

    def test_clips_boxes_to_rotated_frame(self):
        self.assertEqual(rotate_box((-2, 1, 3, 8), 7, 4, 90, clip=True), (0, 0, 3, 3))
        for box in ((-3, 1, -1, 3), (7, 0, 9, 2), (1, 4, 3, 6), (0, -2, 2, 0)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                rotate_box(box, 7, 4, 90, clip=True)

    def test_mirrored_input_is_flipped_before_clockwise_rotation(self):
        self.assertEqual(rotate_box((1, 1, 3, 3), 7, 4, 90, mirrored=True), (1, 4, 3, 6))
        points = ((0, 0), (6, 0), (0, 3), (6, 3), (1, 2))
        self.assertEqual([rotate_point(*p, 7, 4, 90, mirrored=True) for p in points],
                         [(3, 6), (3, 0), (0, 6), (0, 0), (1, 5)])
        self.assertEqual([rotate_point(*p, 7, 4, 180, mirrored=True) for p in points],
                         [(0, 3), (6, 3), (0, 0), (6, 0), (1, 1)])
        self.assertEqual([rotate_point(*p, 7, 4, 270, mirrored=True) for p in points],
                         [(0, 0), (0, 6), (3, 0), (3, 6), (2, 1)])

    def test_rejects_invalid_dimensions_angles_and_boxes(self):
        for args in ((0, 4, 90), (7, -1, 90), (7.5, 4, 90), (7, 4, 45),
                     (True, 4, 90), (7, False, 90), (7, 4, True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rotated_dimensions(*args)
        for box in ((1, 1, 1, 3), (3, 1, 2, 3), (0, 0, float('inf'), 1), (0, 0, float('nan'), 1),
                    (False, 0, 2, 2), (0, False, 2, 2), (0, 0, True, 2), (0, 0, 2, True)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                rotate_box(box, 7, 4, 90)
        for pt in ((True, 0), (0, False)):
            with self.subTest(point=pt), self.assertRaises(ValueError):
                rotate_point(*pt, 7, 4, 90)
        for kwargs in ({'clip': 1}, {'mirrored': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                rotate_box((0, 0, 2, 2), 7, 4, 90, **kwargs)
        with self.assertRaises(ValueError):
            rotate_point(0, 0, 7, 4, 90, mirrored=1)
        with self.assertRaises(ValueError):
            rotate_box((-1, 0, 2, 2), 7, 4, 90)


if __name__ == "__main__":
    unittest.main()
