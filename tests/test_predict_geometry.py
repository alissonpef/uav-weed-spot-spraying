import numpy as np
import pytest
from shapely.geometry import box

from castor_eval.loading import Tile
from castor_eval.predict import _touches_border, pixels_to_local

TILE = Tile("M1_T001", "M1", 100, 100, ((0.0, 10.0), (10.0, 10.0), (10.0, 0.0), (0.0, 0.0)))


def test_pixel_corners_map_to_tile_corners() -> None:
    points_px = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [50.0, 50.0]])
    expected = [[0, 10], [10, 10], [10, 0], [0, 0], [5, 5]]
    assert pixels_to_local(points_px, TILE) == pytest.approx(np.array(expected, dtype=float))


def test_border_margin_is_two_pixels() -> None:
    assert _touches_border(box(2, 40, 20, 60), TILE)
    assert _touches_border(box(40, 40, 98, 60), TILE)
    assert not _touches_border(box(3, 3, 97, 97), TILE)
