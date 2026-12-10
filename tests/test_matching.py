from shapely.geometry import box

from castor_eval.matching import match_greedy, polygon_iou


def test_iou_of_identical_and_disjoint_boxes() -> None:
    assert polygon_iou(box(0, 0, 1, 1), box(0, 0, 1, 1)) == 1.0
    assert polygon_iou(box(0, 0, 1, 1), box(2, 2, 3, 3)) == 0.0


def test_iou_of_degenerate_geometry_is_zero() -> None:
    assert polygon_iou(box(0, 0, 0, 0), box(0, 0, 0, 0)) == 0.0


def test_higher_confidence_prediction_takes_the_plant_first() -> None:
    plants = [box(0, 0, 2, 2)]
    predictions = [box(0, 0, 2, 1.2), box(0, 0, 2, 2)]  # the first one has IoU 0.6
    assert match_greedy(predictions, plants, 0.5) == {0: 0}


def test_prediction_below_iou_threshold_does_not_match() -> None:
    assert match_greedy([box(0, 0, 2, 0.8)], [box(0, 0, 2, 2)], 0.5) == {}


def test_empty_inputs_match_nothing() -> None:
    assert match_greedy([], [box(0, 0, 1, 1)], 0.5) == {}
    assert match_greedy([box(0, 0, 1, 1)], [], 0.5) == {}


def test_each_plant_matches_once_and_picks_best_free_plant() -> None:
    plants = [box(0, 0, 2, 2), box(1.5, 0, 3.5, 2)]
    predictions = [box(0, 0, 2, 2), box(1.3, 0, 3.3, 2)]
    assert match_greedy(predictions, plants, 0.3) == {0: 0, 1: 1}
