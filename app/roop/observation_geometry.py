"""Exact image-coordinate quarter-turn and half-open box transforms."""
import math
import numbers


def _frame_size(width, height):
    if (isinstance(width, bool) or not isinstance(width, numbers.Integral) or width <= 0
            or isinstance(height, bool) or not isinstance(height, numbers.Integral) or height <= 0):
        raise ValueError("frame dimensions must be positive integers")
    return int(width), int(height)


def _rotation(degrees):
    if isinstance(degrees, bool) or not isinstance(degrees, numbers.Integral) or degrees not in (90, 180, 270):
        raise ValueError("rotation must be 90, 180, or 270 degrees clockwise")
    return int(degrees)


def rotated_dimensions(width, height, degrees_clockwise):
    """Return (width, height) after an exact clockwise quarter-turn."""
    width, height = _frame_size(width, height)
    degrees_clockwise = _rotation(degrees_clockwise)
    return (height, width) if degrees_clockwise in (90, 270) else (width, height)


def rotate_point(x, y, width, height, degrees_clockwise, *, mirrored=False):
    """Transform an integer pixel-center coordinate into the rotated frame."""
    width, height = _frame_size(width, height)
    degrees_clockwise = _rotation(degrees_clockwise)
    if not isinstance(mirrored, bool):
        raise ValueError("mirrored must be a boolean")
    if (isinstance(x, bool) or not isinstance(x, numbers.Integral)
            or isinstance(y, bool) or not isinstance(y, numbers.Integral)
            or not 0 <= x < width or not 0 <= y < height):
        raise ValueError("pixel-center coordinates must be integers within the frame")
    x, y = int(x), int(y)
    if mirrored:
        x = width - 1 - x
    if degrees_clockwise == 90:
        return height - 1 - y, x
    if degrees_clockwise == 180:
        return width - 1 - x, height - 1 - y
    return y, width - 1 - x


def rotate_box(box, width, height, degrees_clockwise, *, clip=False, mirrored=False):
    """Transform a half-open (x0, y0, x1, y1) box in pixel-edge coordinates.

    ``mirrored`` horizontally flips the input frame before rotating it. Boxes
    outside the source frame are rejected unless ``clip`` is true.
    """
    width, height = _frame_size(width, height)
    degrees_clockwise = _rotation(degrees_clockwise)
    if not isinstance(clip, bool) or not isinstance(mirrored, bool):
        raise ValueError("clip and mirrored must be booleans")
    try:
        x0, y0, x1, y1 = box
    except (TypeError, ValueError):
        raise ValueError("box must contain four finite coordinates") from None
    values = (x0, y0, x1, y1)
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) for v in values):
        raise ValueError("box coordinates must be finite real numbers")
    x0, y0, x1, y1 = map(float, values)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("box must have positive width and height")
    if clip:
        x0, x1 = max(0.0, x0), min(float(width), x1)
        y0, y1 = max(0.0, y0), min(float(height), y1)
        if x0 >= x1 or y0 >= y1:
            raise ValueError("box does not intersect the frame")
    elif x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError("box must be within the frame")

    if mirrored:
        x0, x1 = width - x1, width - x0
    if degrees_clockwise == 90:
        result = (height - y1, x0, height - y0, x1)
    elif degrees_clockwise == 180:
        result = (width - x1, height - y1, width - x0, height - y0)
    else:
        result = (y0, width - x1, y1, width - x0)

    if clip:
        out_width, out_height = rotated_dimensions(width, height, degrees_clockwise)
        ox0, oy0, ox1, oy1 = result
        result = (max(0.0, ox0), max(0.0, oy0), min(float(out_width), ox1), min(float(out_height), oy1))
        if result[0] >= result[2] or result[1] >= result[3]:
            raise ValueError("rotated box does not intersect the frame")
    return tuple(int(v) if v.is_integer() else v for v in result)


def inverse_rotate_box(box, width, height, degrees_clockwise, *, clip=False):
    """Map a rotated-frame box back to its original frame coordinates."""
    width, height = _frame_size(width, height)
    degrees_clockwise = _rotation(degrees_clockwise)
    turned_width, turned_height = rotated_dimensions(width, height, degrees_clockwise)
    inverse_degrees = 360 - degrees_clockwise
    return rotate_box(box, turned_width, turned_height, inverse_degrees, clip=clip)
