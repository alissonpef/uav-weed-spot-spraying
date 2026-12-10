"""Loading of the minimal dataset and of the published predictions.

All coordinates are in a local metric frame per map (`local_m`): x east and y north, in meters,
obtained from UTM by a translation of an integer multiple of 20 m. Areas, IoU and the 20 x 20 m
bootstrap block grid are therefore the same as in the original UTM.
"""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

CORNER_COLUMNS = ("ul", "ur", "lr", "ll")


@dataclass(frozen=True)
class Tile:
    """Test tile: name, map, size in pixels and corners in `local_m`."""

    name: str
    map_id: str
    width_px: int
    height_px: int
    corners_m: tuple[tuple[float, float], ...]

    @property
    def footprint_m(self) -> Polygon:
        """Outline of the tile in `local_m`."""
        return Polygon(self.corners_m)


@dataclass(frozen=True)
class Plant:
    """Ground-truth plant (polygon clipped to the evaluated area)."""

    plant_id: str
    map_id: str
    geometry_m: BaseGeometry
    full_area_m2: float
    size_class: str


@dataclass(frozen=True)
class Prediction:
    """Predicted instance, already stitched across tiles, with the model confidence."""

    map_id: str
    geometry_m: BaseGeometry
    confidence: float


@dataclass(frozen=True)
class PredictionSet:
    """Predictions of one trained model (one seed) and the threshold frozen on validation."""

    run_id: str
    conf_threshold: float
    predictions: tuple[Prediction, ...]


def _tile_from_row(row: dict[str, str]) -> Tile:
    corners = tuple(
        (float(row[f"{corner}_x_m"]), float(row[f"{corner}_y_m"])) for corner in CORNER_COLUMNS
    )
    return Tile(row["tile"], row["map"], int(row["width_px"]), int(row["height_px"]), corners)


def load_tiles(tiles_csv: Path) -> list[Tile]:
    """Read `tiles.csv` (one tile per row, corners in `local_m`)."""
    with tiles_csv.open(encoding="utf-8", newline="") as handle:
        return [_tile_from_row(row) for row in csv.DictReader(handle)]


def footprints_by_map(tiles: list[Tile]) -> dict[str, BaseGeometry]:
    """Evaluated area of each map: the union of its test tiles."""
    map_ids = sorted({tile.map_id for tile in tiles})
    return {
        map_id: unary_union([t.footprint_m for t in tiles if t.map_id == map_id])
        for map_id in map_ids
    }


def _read_features(geojson_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a GeoJSON file, gzip-compressed (`.gz`) or not."""
    raw = geojson_path.read_bytes()
    if geojson_path.suffix == ".gz":
        raw = gzip.decompress(raw)
    document = json.loads(raw.decode("utf-8"))
    features = document.get("features")
    if not isinstance(features, list):
        raise ValueError(f"GeoJSON without a feature list: {geojson_path}")
    return document, features


def _plant_from_feature(feature: dict[str, Any]) -> Plant:
    props = feature["properties"]
    return Plant(
        plant_id=str(props["plant_id"]),
        map_id=str(props["map"]),
        geometry_m=shape(feature["geometry"]),
        full_area_m2=float(props["full_area_m2"]),
        size_class=str(props.get("size_class", "")),
    )


def load_plants(plants_geojson: Path) -> list[Plant]:
    """Read the per-plant ground truth (`plants.geojson`)."""
    _, features = _read_features(plants_geojson)
    return [_plant_from_feature(feature) for feature in features]


def load_predictions(predictions_geojson: Path) -> PredictionSet:
    """Read the predictions of one seed; file order breaks ties between equal confidences."""
    document, features = _read_features(predictions_geojson)
    predictions = tuple(
        Prediction(
            str(feature["properties"]["map"]),
            shape(feature["geometry"]),
            float(feature["properties"]["confidence"]),
        )
        for feature in features
    )
    default_run_id = predictions_geojson.name.split(".")[0]
    return PredictionSet(
        run_id=str(document.get("run_id", default_run_id)),
        conf_threshold=float(document["conf_threshold"]),
        predictions=predictions,
    )
