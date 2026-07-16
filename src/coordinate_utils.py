"""Coordinate conversion and geometry utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def euclidean_distance(
    x1: Any, y1: Any, x2: Any, y2: Any
) -> float | np.ndarray:
    """Return Euclidean distance while propagating missing coordinates."""

    result = np.hypot(
        np.asarray(x1, dtype=float) - np.asarray(x2, dtype=float),
        np.asarray(y1, dtype=float) - np.asarray(y2, dtype=float),
    )
    return float(result) if result.ndim == 0 else result


def normalized_to_metres(
    x: Any,
    y: Any,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert coordinates from the Metrica-style [0, 1] scale to metres.

    The internal origin is the lower-left corner: x is in [0, pitch length]
    and y is in [0, pitch width]. Missing values remain missing.
    """

    x_m = np.asarray(x, dtype=float) * pitch_length_m
    # Metrica's normalized origin is top-left; invert y for a conventional
    # lower-left plotting/geometry origin.
    y_m = (1.0 - np.asarray(y, dtype=float)) * pitch_width_m
    if x_m.ndim == 0:
        return float(x_m), float(y_m)
    return x_m, y_m


def flip_pitch_coordinates(
    x: Any,
    y: Any,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Rotate coordinates 180 degrees so attack direction is reversed."""

    flipped_x = pitch_length_m - np.asarray(x, dtype=float)
    flipped_y = pitch_width_m - np.asarray(y, dtype=float)
    if flipped_x.ndim == 0:
        return float(flipped_x), float(flipped_y)
    return flipped_x, flipped_y


def looks_normalized(*coordinate_arrays: Any) -> bool:
    """Infer whether finite coordinates use a [0, 1] normalized scale."""

    finite_parts: list[np.ndarray] = []
    for values in coordinate_arrays:
        array = np.asarray(values, dtype=float).ravel()
        finite = array[np.isfinite(array)]
        if finite.size:
            finite_parts.append(finite)
    if not finite_parts:
        return False
    combined = np.concatenate(finite_parts)
    return bool(combined.min() >= -0.05 and combined.max() <= 1.05)
