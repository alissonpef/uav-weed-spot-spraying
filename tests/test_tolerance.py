import numpy as np
import pytest
from shapely.geometry import box

from castor_eval.bootstrap import seed_mean_interval
from castor_eval.evaluation import evaluate_run
from castor_eval.loading import Plant, Prediction
from castor_eval.tolerance import ToleranceCounts, evaluate_tolerant

# Two touching crowns and an isolated one.
PLANTS = [
    Plant("A", "M1", box(0, 0, 2, 2), 4.0, "adult"),
    Plant("B", "M1", box(2, 0, 4, 2), 4.0, "adult"),
    Plant("C", "M1", box(30, 30, 32, 32), 4.0, "adult"),
]
FOOTPRINTS = {"M1": box(0, 0, 40, 40)}


def _pred(bounds: tuple[float, float, float, float], confidence: float = 0.9) -> Prediction:
    return Prediction("M1", box(*bounds), confidence)


def test_merged_prediction_is_an_error_only_under_the_strict_rule() -> None:
    merged = [_pred((0, 0, 4, 2.2)), _pred((30, 30, 32, 32))]  # IoU 0.45 with each crown
    strict = evaluate_run(merged, PLANTS, FOOTPRINTS, 0.5)
    tolerant = evaluate_tolerant(merged, PLANTS, ["M1"], 0.5)
    assert (strict.counts.tp, strict.counts.fp, strict.counts.fn) == (1, 1, 2)
    assert tolerant.counts == ToleranceCounts(covered=3, n_plants=3, valid=2, n_predictions=2)
    assert tolerant.counts.f1 == pytest.approx(1.0)
    assert tolerant.covered_plants == {("M1", "A"), ("M1", "B"), ("M1", "C")}


def test_coverage_and_validity_use_the_half_area_threshold() -> None:
    # Covers 40% of A and 60% of B; lies entirely over plants.
    partial = [_pred((1.2, 0, 3.2, 2.0))]
    result = evaluate_tolerant(partial, PLANTS, ["M1"], 0.5)
    assert result.covered_plants == {("M1", "B")}
    assert result.counts.valid == 1
    assert evaluate_tolerant(partial, PLANTS, ["M1"], 0.5, cover_min=0.7).counts.covered == 0
    # One over A and another 100% off any plant.
    off = evaluate_tolerant(
        [_pred((1.2, 0, 2.0, 2.0)), _pred((10, 10, 10.8, 12))], PLANTS, ["M1"], 0.5
    )
    assert (off.counts.valid, off.counts.n_predictions) == (1, 2)


def test_predictions_below_the_threshold_are_ignored() -> None:
    result = evaluate_tolerant([_pred((0, 0, 2, 2), 0.2)], PLANTS, ["M1"], 0.5)
    assert result.counts == ToleranceCounts(0, 3, 0, 0)
    assert result.counts.f1 == 0.0


def test_block_rows_add_up_and_feed_the_bootstrap() -> None:
    result = evaluate_tolerant([_pred((0, 0, 4, 2)), _pred((10, 10, 11, 11))], PLANTS, ["M1"], 0.5)
    sums = np.array(list(result.block_rows().values())).sum(axis=0)
    c = result.counts
    assert tuple(sums) == (c.covered, c.n_plants, c.valid, c.n_predictions)
    assert float(result.statistic(sums.astype(float))) == pytest.approx(c.f1)
    interval = seed_mean_interval([result], n_resamples=100)
    assert interval.estimate_pp == pytest.approx(100 * c.f1)


def test_prediction_over_castor_outside_the_ground_truth_is_not_an_error() -> None:
    # Castor plant outside the ground truth at (10, 10)-(12, 12): predictions over it are ignored.
    excluded = {"M1": [box(10, 10, 12, 12)]}
    preds = [_pred((0, 0, 2, 2)), _pred((10, 10, 12, 11.5)), _pred((20, 20, 22, 22))]
    strict = evaluate_run(preds, PLANTS, FOOTPRINTS, 0.5, excluded=excluded)
    assert (strict.counts.tp, strict.counts.fp, strict.counts.fn) == (1, 1, 2)
    assert evaluate_run(preds, PLANTS, FOOTPRINTS, 0.5).counts.fp == 2
    tolerant = evaluate_tolerant(preds, PLANTS, ["M1"], 0.5, excluded=excluded)
    assert (tolerant.counts.valid, tolerant.counts.n_predictions) == (1, 2)
    # Only a third of the prediction over the castor plant: still a false positive.
    wide = [_pred((10, 10, 16, 12))]
    assert evaluate_run(wide, PLANTS, FOOTPRINTS, 0.5, excluded=excluded).counts.fp == 1
