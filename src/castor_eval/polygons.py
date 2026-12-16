"""Spray polygons: the zone goes through the rectangle decomposition (MRR).

The MRR comes from the `spot_spraying_polygons` program
(https://github.com/alissonpef/spot_spraying_polygons), which is not part of this package: pass
the repository folder and it is imported from there. Each connected component of a map's
evaluated area (contiguous tiles) is treated as one field of the program; `local_m` is a
translation of UTM, so the program runs in meters without reprojection.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from castor_eval.zones import ZonesByMap

MRR_SETTINGS: dict[str, Any] = {
    "coverage_method": "mrr",
    "weed_buffer_m": 0.0,
    "merge_distance_m": 5.0,
    "negative_buffer_m": 0.0,
    "min_polygon_area_m2": 0.0,
    "rectangle_min_fill_ratio": 0.45,
    "rectangle_max_depth": 6,
}
"""Paper settings: the zone already includes the 1.0 m buffer, so MRR does not dilate it again."""


@dataclass(frozen=True)
class SprayPolygons:
    """Polygons generated per map and their union (to be scored with `score_zone`)."""

    polygons: dict[str, list[BaseGeometry]] = field(default_factory=dict)

    @property
    def n_polygons(self) -> int:
        """Total number of polygons generated, over all maps."""
        return sum(len(parts) for parts in self.polygons.values())

    @property
    def area_m2(self) -> float:
        """Total area of the generated polygons (m²)."""
        return sum(float(p.area) for parts in self.polygons.values() for p in parts)

    def as_zones(self) -> ZonesByMap:
        """Polygons of each map merged into a zone, to be scored with `score_zone`."""
        return {
            map_id: unary_union(parts) if parts else None for map_id, parts in self.polygons.items()
        }


def _spot_modules(spot_dir: Path) -> tuple[Any, Any, Any]:
    root = str(spot_dir.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    engine = importlib.import_module("src.algorithms.engine")
    config = importlib.import_module("src.core.config")
    geometry = importlib.import_module("src.geo.geometry")
    return engine, config, geometry


def spray_polygons(
    zones: ZonesByMap,
    footprints_m: Mapping[str, BaseGeometry],
    spot_dir: Path,
    settings: Mapping[str, Any] | None = None,
) -> SprayPolygons:
    """Run the MRR on each map's zone, one component of the evaluated area at a time.

    Args:
        zones: Zone per map in `local_m` (see `build_zone`).
        footprints_m: Evaluated area of each map; each connected component is one MRR field.
        spot_dir: Folder of the `spot_spraying_polygons` repository.
        settings: `AlgorithmConfig` parameters; `MRR_SETTINGS` (meters) by default.
    """
    engine, config_module, geometry = _spot_modules(spot_dir)
    config = config_module.AlgorithmConfig(**(settings or MRR_SETTINGS))
    config.validate()
    result: dict[str, list[BaseGeometry]] = {}
    for map_id, footprint in footprints_m.items():
        zone = zones.get(map_id)
        polygons: list[BaseGeometry] = []
        result[map_id] = polygons
        if zone is None:
            continue
        for field_polygon in geometry.to_polygon_list(footprint):
            parts = [
                part
                for part in geometry.to_polygon_list(zone.intersection(field_polygon))
                if part.area > 0
            ]
            if not parts:
                continue
            output = engine.generate_spray_geometry_for_field(parts, [], field_polygon, config)
            polygons.extend(p for p in geometry.to_polygon_list(output) if not p.is_empty)
    return SprayPolygons(result)
