"""Synthetic fixtures: one 40 x 20 m map with two tiles and three plants."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from shapely.geometry import box, mapping

PLANTS = [
    # (id, box in local_m, class)
    ("P1", (2.0, 2.0, 4.0, 4.0), "adult"),
    ("P2", (25.0, 5.0, 27.0, 7.0), "adult"),
    ("P3", (30.0, 12.0, 32.0, 14.0), "medium"),
]


def write_dataset(root: Path) -> Path:
    dataset = root / "dataset"
    dataset.mkdir()
    with (dataset / "tiles.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["tile", "map", "width_px", "height_px"]
            + [f"{c}_{a}_m" for c in ("ul", "ur", "lr", "ll") for a in ("x", "y")]
        )
        writer.writerow(["M1_T001", "M1", 100, 100, 0, 20, 20, 20, 20, 0, 0, 0])
        writer.writerow(["M1_T002", "M1", 100, 100, 20, 20, 40, 20, 40, 0, 20, 0])
    features = [
        {
            "type": "Feature",
            "properties": {
                "plant_id": pid,
                "map": "M1",
                "full_area_m2": 4.0,
                "size_class": size_class,
            },
            "geometry": mapping(box(*bounds)),
        }
        for pid, bounds, size_class in PLANTS
    ]
    document = {"type": "FeatureCollection", "features": features}
    (dataset / "plants.geojson").write_text(json.dumps(document), encoding="utf-8")
    return dataset


def write_predictions(
    path: Path, boxes: list[tuple[tuple[float, float, float, float], float]], tau: float
) -> Path:
    features = [
        {
            "type": "Feature",
            "properties": {"map": "M1", "confidence": confidence},
            "geometry": mapping(box(*bounds)),
        }
        for bounds, confidence in boxes
    ]
    document = {"type": "FeatureCollection", "run_id": path.stem, "conf_threshold": tau}
    path.write_text(json.dumps({**document, "features": features}), encoding="utf-8")
    return path


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    return write_dataset(tmp_path)
