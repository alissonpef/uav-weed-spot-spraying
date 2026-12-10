from shapely.geometry import box

from castor_eval.stitching import TileInstance, stitch


def _inst(
    bounds: tuple[float, float, float, float], conf: float, tile: str, border: bool
) -> TileInstance:
    return TileInstance(box(*bounds), conf, (tile,), border)


def test_border_fragments_from_neighbor_tiles_are_merged() -> None:
    left = _inst((8.0, 0.0, 10.0, 2.0), 0.6, "A", True)
    right = _inst((10.03, 0.0, 11.0, 2.0), 0.9, "B", True)
    merged = stitch([left, right])
    assert len(merged) == 1
    assert merged[0].confidence == 0.9
    assert merged[0].source_tiles == ("A", "B")
    assert merged[0].geometry_m.area > 5.9


def test_instances_of_the_same_tile_never_merge() -> None:
    a = _inst((0.0, 0.0, 1.0, 1.0), 0.5, "A", True)
    b = _inst((1.0, 0.0, 2.0, 1.0), 0.7, "A", True)
    assert len(stitch([a, b])) == 2


def test_gap_wider_than_tolerance_keeps_two_plants() -> None:
    left = _inst((8.0, 0.0, 10.0, 2.0), 0.6, "A", True)
    right = _inst((10.2, 0.0, 11.0, 2.0), 0.9, "B", True)
    assert len(stitch([left, right])) == 2


def test_overlapping_duplicates_merge_without_border() -> None:
    a = _inst((0.0, 0.0, 2.0, 2.0), 0.4, "A", False)
    b = _inst((0.2, 0.0, 2.2, 2.0), 0.8, "B", False)
    assert len(stitch([a, b])) == 1


def test_output_is_sorted_by_decreasing_confidence_and_empty_is_empty() -> None:
    a = _inst((0.0, 0.0, 1.0, 1.0), 0.2, "A", False)
    b = _inst((5.0, 5.0, 6.0, 6.0), 0.8, "B", False)
    assert [i.confidence for i in stitch([a, b])] == [0.8, 0.2]
    assert stitch([]) == []
