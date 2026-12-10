from pathlib import Path

import pytest
from conftest import write_predictions

from castor_eval.evaluation import Counts, RunEvaluation, evaluate_run
from castor_eval.loading import footprints_by_map, load_plants, load_predictions, load_tiles

HIT_P1 = ((2.0, 2.0, 4.0, 4.0), 0.9)
HIT_P3 = ((30.0, 12.0, 32.0, 14.0), 0.8)
FALSE_POSITIVE = ((10.0, 10.0, 11.0, 11.0), 0.7)
LOW_CONFIDENCE_HIT_P2 = ((25.0, 5.0, 27.0, 7.0), 0.1)


Box = tuple[tuple[float, float, float, float], float]


def _evaluate(dataset_dir: Path, tmp_path: Path, boxes: list[Box]) -> RunEvaluation:
    preds = load_predictions(write_predictions(tmp_path / "run.geojson", boxes, 0.5))
    plants = load_plants(dataset_dir / "plants.geojson")
    footprints = footprints_by_map(load_tiles(dataset_dir / "tiles.csv"))
    return evaluate_run(preds.predictions, plants, footprints, preds.conf_threshold)


def test_counts_metrics_and_zero_division() -> None:
    assert Counts(0, 0, 0).f1 == 0.0
    assert Counts(0, 0, 0).precision == 0.0
    assert Counts(0, 0, 0).recall == 0.0
    counts = Counts(tp=3, fp=1, fn=2)
    assert counts.precision == pytest.approx(0.75)
    assert counts.recall == pytest.approx(0.6)
    assert counts.f1 == pytest.approx(6 / 9)


def test_hits_false_positives_and_predictions_below_threshold(
    dataset_dir: Path, tmp_path: Path
) -> None:
    run = _evaluate(dataset_dir, tmp_path, [HIT_P1, HIT_P3, FALSE_POSITIVE, LOW_CONFIDENCE_HIT_P2])
    assert run.counts == Counts(tp=2, fp=1, fn=1)


def test_fp_per_ha_uses_the_union_of_tiles(dataset_dir: Path, tmp_path: Path) -> None:
    run = _evaluate(dataset_dir, tmp_path, [FALSE_POSITIVE])
    assert run.evaluated_area_ha == pytest.approx(0.08)
    assert run.fp_per_ha == pytest.approx(12.5)


def test_blocks_of_20_m_partition_the_counts(dataset_dir: Path, tmp_path: Path) -> None:
    run = _evaluate(dataset_dir, tmp_path, [HIT_P1, FALSE_POSITIVE])
    assert run.blocks == {("M1", 0, 0): Counts(1, 1, 0), ("M1", 1, 0): Counts(0, 0, 2)}


def test_empty_predictions_miss_every_plant(dataset_dir: Path, tmp_path: Path) -> None:
    run = _evaluate(dataset_dir, tmp_path, [])
    assert run.counts == Counts(tp=0, fp=0, fn=3)
    assert run.detected_by_size_class == {"adult": (0, 2), "medium": (0, 1)}
