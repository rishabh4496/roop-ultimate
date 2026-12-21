"""P2A rotation contract against an independent oracle (numpy rot90 on an index grid).

Pixel-centre points and half-open boxes are checked over every small frame shape and every
clockwise quarter-turn, with and without a horizontal mirror. Exact integer equality."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.observation_geometry import inverse_rotate_box, rotate_box, rotate_point  # noqa: E402


def _oracle_grid(width, height, degrees, mirrored):
    grid = np.arange(width * height).reshape(height, width)
    if mirrored:
        grid = grid[:, ::-1]
    return np.rot90(grid, {90: -1, 180: 2, 270: 1}[degrees])


class RotationOracleTest(unittest.TestCase):

    def test_points_match_the_rot90_oracle(self):
        for width, height in [(7, 3), (5, 5), (1, 4), (4, 6)]:
            for degrees in (90, 180, 270):
                for mirrored in (False, True):
                    rotated = _oracle_grid(width, height, degrees, mirrored)
                    for y in range(height):
                        for x in range(width):
                            xr, yr = rotate_point(x, y, width, height, degrees, mirrored=mirrored)
                            with self.subTest(w=width, h=height, deg=degrees, mirrored=mirrored, x=x, y=y):
                                self.assertEqual(rotated[yr, xr], y * width + x)   # the source pixel itself

    def test_half_open_boxes_cover_the_same_pixels_and_invert(self):
        for width, height in [(6, 4), (5, 3)]:
            for degrees in (90, 180, 270):
                for x0 in range(width):
                    for x1 in range(x0 + 1, width + 1):
                        for y0 in range(height):
                            for y1 in range(y0 + 1, height + 1):
                                box = (x0, y0, x1, y1)
                                mapped = rotate_box(box, width, height, degrees)
                                src = {(x, y) for x in range(x0, x1) for y in range(y0, y1)}
                                image = {rotate_point(x, y, width, height, degrees) for x, y in src}
                                dst = {(x, y) for x in range(mapped[0], mapped[2]) for y in range(mapped[1], mapped[3])}
                                with self.subTest(box=box, deg=degrees, frame=(width, height)):
                                    self.assertEqual(image, dst)
                                    self.assertEqual(tuple(inverse_rotate_box(mapped, width, height, degrees)), box)

    def test_control_rotating_only_min_max_corners_is_wrong(self):
        # The contract says transform ALL four corners: a box that spans a corner shows the difference.
        width, height, box = 6, 4, (0, 0, 2, 1)
        mapped = rotate_box(box, width, height, 90)
        corners = [rotate_point(x, y, width, height, 90) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
        # Control: the rotated half-open y-span (y0, y1) differs from the min/max y of the four rotated
        # pixel-centre corners, so a shortcut that takes only corner min/max would be detectably wrong here.
        self.assertNotEqual((mapped[1], mapped[3]), (min(c[1] for c in corners), max(c[1] for c in corners)))


if __name__ == "__main__":
    unittest.main()
