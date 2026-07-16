"""Tests for pitch coordinate and geometry utilities."""

import numpy as np

from src.coordinate_utils import (
    euclidean_distance,
    flip_pitch_coordinates,
    normalized_to_metres,
)


def test_euclidean_distance() -> None:
    assert euclidean_distance(0, 0, 3, 4) == 5.0


def test_coordinate_conversion() -> None:
    x, y = normalized_to_metres(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(x, [0.0, 52.5, 105.0])
    np.testing.assert_allclose(y, [68.0, 34.0, 0.0])


def test_pitch_flip() -> None:
    x, y = flip_pitch_coordinates(20.0, 10.0)
    assert x == 85.0
    assert y == 58.0


def test_missing_coordinate_handling() -> None:
    distances = euclidean_distance([0.0, np.nan], [0.0, 1.0], [1.0, 2.0], [0.0, 2.0])
    assert distances[0] == 1.0
    assert np.isnan(distances[1])
