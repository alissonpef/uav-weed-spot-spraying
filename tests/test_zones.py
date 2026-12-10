import gzip
import json
import math
from pathlib import Path

import pytest
from shapely.geometry import box, mapping

from castor_eval.bootstrap import seed_mean_interval
from castor_eval.loading import Plant, Prediction
from castor_eval.zones import (
    build_zone,
    load_excluded,
    load_footprints,
    load_zone_layer,
    missed_in_all,
    score_zone,
)

FOOTPRINTS = {"M1": box(0, 0, 40, 20)}
PLANTS = [
    Plant("P1", "M1", box(5, 5, 7, 7), 4.0, ""),
    Plant("P2", "M1", box(30, 5, 32, 7), 4.0, ""),
]


def test_build_zone_dilates_kept_predictions_and_clips_to_the_footprint() -> None:
    predictions = [
        Prediction("M1", box(5, 5, 7, 7), 0.9),
        Prediction("M1", box(39, 10, 40, 11), 0.9),  # on the edge: half of the disc falls outside F
        Prediction("M1", box(20, 10, 22, 12), 0.1),  # below the threshold
    ]
    zones = build_zone(predictions, 0.5, FOOTPRINTS, 1.0)
    zone = zones["M1"]
    assert zone is not None
    inner = 4 + 4 * 2 * 1.0 + math.pi
    edge = 1 + 1 * 2 + 1 * 1 + math.pi / 2  # 1 x 1 dilated, without the eastern strip
    assert zone.area == pytest.approx(inner + edge, rel=1e-3)
    assert zone.within(FOOTPRINTS["M1"].buffer(1e-9))


def test_build_zone_without_predictions_is_none() -> None:
    assert build_zone([], 0.5, FOOTPRINTS, 1.5) == {"M1": None}


def test_score_zone_measures_coverage_against_original_plants() -> None:
    zones = {"M1": box(5, 5, 6, 7)}  # half of P1, none of P2
    result = score_zone(zones, PLANTS, FOOTPRINTS, protection_radius_m=1.0)
    assert result.n_plants == 2
    assert result.coverage_recall(0.5) == pytest.approx(0.5)
    assert result.coverage_recall(0.9) == 0.0
    assert result.clean_area_m2 == 0.0
    assert result.footprint_area_m2 == 800.0


def test_clean_area_is_outside_the_protected_ring_and_counts_per_plant() -> None:
    zones = {"M1": box(15, 5, 17, 7)}  # 4 m² away from any annotated plant
    result = score_zone(zones, PLANTS, FOOTPRINTS, protection_radius_m=1.5)
    assert result.clean_area_m2 == pytest.approx(4.0)
    assert result.clean_m2_per_plant == pytest.approx(2.0)
    assert result.clean_pct_of_zone == pytest.approx(100.0)
    assert result.clean_pct_of_footprint == pytest.approx(0.5)


def test_excluded_plants_protect_area_but_do_not_count() -> None:
    zones = {"M1": box(15, 5, 17, 7)}
    excluded = {"M1": [box(15.5, 5.5, 16.5, 6.5)]}
    result = score_zone(zones, PLANTS, FOOTPRINTS, excluded=excluded, protection_radius_m=1.5)
    assert result.n_plants == 2
    assert result.clean_area_m2 == pytest.approx(0.0)


def test_recall_blocks_feed_the_bootstrap_and_missed_in_all() -> None:
    hit_p1 = score_zone({"M1": box(5, 5, 7, 7)}, PLANTS, FOOTPRINTS)
    hit_both = score_zone({"M1": box(5, 5, 32, 7)}, PLANTS, FOOTPRINTS)
    interval = seed_mean_interval(
        [hit_p1.recall_blocks(0.9), hit_both.recall_blocks(0.9)], n_resamples=100
    )
    assert interval.estimate_pp == pytest.approx(75.0)
    assert missed_in_all([hit_p1, hit_both], 0.9) == 0
    assert missed_in_all([hit_p1], 0.9) == 1
    assert missed_in_all([], 0.9) == 0


def _write(path: Path, features: list[dict[str, object]], **extra: object) -> Path:
    document = {"type": "FeatureCollection", **extra, "features": features}
    raw = json.dumps(document).encode("utf-8")
    path.write_bytes(gzip.compress(raw) if path.suffix == ".gz" else raw)
    return path


def test_zone_layer_footprints_and_excluded_round_trip(tmp_path: Path) -> None:
    feature = {"type": "Feature", "properties": {"map": "M1"}, "geometry": mapping(box(0, 0, 2, 2))}
    layer_path = _write(tmp_path / "Z.geojson.gz", [feature], zone_id="Z", seed=1)
    layer = load_zone_layer(layer_path)
    assert layer.zone_id == "Z"
    assert layer.metadata["seed"] == 1
    assert layer.zones["M1"] is not None
    assert layer.zones["M1"].area == pytest.approx(4.0)
    footprints = load_footprints(_write(tmp_path / "f.geojson", [feature]))
    assert footprints["M1"].area == pytest.approx(4.0)
    assert load_excluded(tmp_path / "missing.geojson") == {}
    assert len(load_excluded(_write(tmp_path / "e.geojson", [feature, feature]))["M1"]) == 2
