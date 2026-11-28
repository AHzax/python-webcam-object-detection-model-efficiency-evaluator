"""Validation and continuous-coordinate box geometry."""

import math
from numbers import Real


def validate_box(box: object, context: str = "box") -> tuple[float, float, float, float]:
    """Return four finite coordinates with strictly positive width and height."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{context} must contain exactly four numbers")

    coordinates = []
    for index, value in enumerate(box):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{context}[{index}] must be a finite number")
        try:
            coordinate = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{context}[{index}] must be a finite number") from error
        if not math.isfinite(coordinate):
            raise ValueError(f"{context}[{index}] must be a finite number")
        coordinates.append(coordinate)

    x_min, y_min, x_max, y_max = coordinates
    if x_max <= x_min:
        raise ValueError(f"{context} must have positive width (x_max > x_min)")
    if y_max <= y_min:
        raise ValueError(f"{context} must have positive height (y_max > y_min)")
    return x_min, y_min, x_max, y_max


def intersection_over_union(box_a: object, box_b: object) -> float:
    """Return shared area / union area, with no inclusive-pixel adjustment."""
    a = validate_box(box_a, "box_a")
    b = validate_box(box_b, "box_b")
    if min(a[2], b[2]) <= max(a[0], b[0]):
        return 0.0
    if min(a[3], b[3]) <= max(a[1], b[1]):
        return 0.0

    # Scaling each axis by a power of two leaves IoU unchanged and avoids
    # overflowing areas for large coordinates or underflowing tiny areas.
    x_exponent = math.frexp(max(abs(a[0]), abs(a[2]), abs(b[0]), abs(b[2])))[1]
    y_exponent = math.frexp(max(abs(a[1]), abs(a[3]), abs(b[1]), abs(b[3])))[1]
    a = tuple(math.ldexp(value, -exponent) for value, exponent in
              zip(a, (x_exponent, y_exponent, x_exponent, y_exponent)))
    b = tuple(math.ldexp(value, -exponent) for value, exponent in
              zip(b, (x_exponent, y_exponent, x_exponent, y_exponent)))

    intersection_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    intersection_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection_area = intersection_width * intersection_height
    if intersection_area == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union_area = area_a + area_b - intersection_area
    return intersection_area / union_area
