"""Spray zone: construction from the plant map and per-plant evaluation.

Pipeline zone (strategy E3, dilate after inference), per map:
    Z = (U P_j, s_j >= τ) ⊕ B_r  ∩  F
with P_j the stitched predictions, B_r the disc of radius r and F the evaluated area.

Evaluation, against the ORIGINAL ground-truth polygons (G_i):
    C_i = |G_i ∩ Z| / |G_i|,   TR@k = fraction of plants with C_i >= k
    W   = |Z \\ U(H_l ⊕ B_r)| / N   (m² of clean area sprayed per annotated plant)
where N is the number of evaluated plants and H_l also includes the real castor plants outside
the ground truth (`excluded_plants.geojson`): they are left out of TR@k and N, but spraying a
real castor plant is not waste, so their surroundings are protected.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from castor_eval.evaluation import BlockKey, block_key
from castor_eval.loading import Plant, Prediction

ZONE_QUAD_SEGS = 64
"""Segments per quarter circle of the disc that dilates the predictions (pipeline zone)."""
PROTECTION_QUAD_SEGS = 16
"""Segments per quarter circle of the protected surroundings of plants (Shapely default)."""
DEFAULT_THRESHOLDS = (0.25, 0.5, 0.6, 0.75, 0.9)

ZonesByMap = dict[str, BaseGeometry | None]


@dataclass(frozen=True)
class ZoneLayer:
    """Saved zone of one run (one model, strategy, grid and seed)."""

    zone_id: str
    metadata: dict[str, Any]
    zones: ZonesByMap


@dataclass(frozen=True)
class ZoneRecall:
    """Plants reached (C_i >= k) and plants per block, for the TR@k bootstrap."""

    blocks: dict[BlockKey, tuple[int, int]]

    def block_rows(self) -> Mapping[BlockKey, Sequence[float]]:
        """Plants reached and plants of each block (for the bootstrap)."""
        return self.blocks

    def statistic(self, summed: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """TR@k (fraction from 0 to 1) of the summed counts (reached, plants)."""
        hits, total = summed[..., 0], summed[..., 1]
        return np.divide(hits, total, out=np.zeros_like(hits), where=total > 0)


@dataclass(frozen=True)
class ZoneEvaluation:
    """Zone of one seed scored against the ground truth, summed over maps.

    `coverages[i]` is C_i (fraction from 0 to 1) of plant `plant_keys[i]`, which lies in block
    `plant_blocks[i]`. Areas in m²; `n_zone_parts` counts the disjoint polygons of the zone.
    """

    plant_keys: tuple[tuple[str, str], ...]
    coverages: npt.NDArray[np.float64]
    plant_blocks: tuple[BlockKey, ...]
    zone_area_m2: float
    clean_area_m2: float
    footprint_area_m2: float
    n_zone_parts: int
    plant_area_m2: float = 0.0
    missed_plant_area_m2: float = 0.0
    protected_area_m2: float = 0.0
    hit_protected_area_m2: float = 0.0

    @property
    def n_plants(self) -> int:
        return len(self.plant_keys)

    def coverage_recall(self, k: float) -> float:
        """TR@k / TR@k: fraction of plants with at least `k` of the crown in the zone."""
        return float(np.mean(self.coverages >= k)) if self.n_plants else 0.0

    def target_recall(self, k: float) -> float:
        """TR@k alias for `coverage_recall(k)` (COMPAG spraying-zone convention)."""
        return self.coverage_recall(k)

    @property
    def zone_m2_per_plant(self) -> float:
        """Total zone area (m²) per annotated plant."""
        return self.zone_area_m2 / self.n_plants if self.n_plants else 0.0

    @property
    def clean_m2_per_plant(self) -> float:
        """W: clean area sprayed per annotated plant."""
        return self.clean_area_m2 / self.n_plants if self.n_plants else 0.0

    @property
    def clean_pct_of_zone(self) -> float:
        """Percentage of the zone that is clean area (outside the protected plant surroundings)."""
        return 100.0 * self.clean_area_m2 / self.zone_area_m2 if self.zone_area_m2 else 0.0

    @property
    def sprayed_pct_of_footprint(self) -> float:
        """Area (%): percentage of the evaluated area covered by the predicted spray zone."""
        return 100.0 * self.zone_area_m2 / self.footprint_area_m2 if self.footprint_area_m2 else 0.0

    @property
    def clean_pct_of_footprint(self) -> float:
        """Waste (%): percentage of the evaluated area that is sprayed outside the 1.5 m ring."""
        return (
            100.0 * self.clean_area_m2 / self.footprint_area_m2 if self.footprint_area_m2 else 0.0
        )

    @property
    def missed_pct_of_plants(self) -> float:
        """Missed (%): percentage of annotated plant area left uncovered by the zone."""
        return (
            100.0 * self.missed_plant_area_m2 / self.plant_area_m2 if self.plant_area_m2 else 0.0
        )

    @property
    def dice_micro(self) -> float:
        """Global Dice (F1) of the predicted zone against the reference 1.5 m ring."""
        denom = self.zone_area_m2 + self.protected_area_m2
        return 2.0 * self.hit_protected_area_m2 / denom if denom > 0 else 0.0

    @property
    def fp_ratio(self) -> float:
        """False-positive ratio (1 - Precision) of the predicted zone against the 1.5 m ring."""
        return (
            1.0 - self.hit_protected_area_m2 / self.zone_area_m2 if self.zone_area_m2 > 0 else 0.0
        )

    @property
    def fn_ratio(self) -> float:
        """False-negative ratio (1 - Recall) of the predicted zone against the 1.5 m ring."""
        return (
            1.0 - self.hit_protected_area_m2 / self.protected_area_m2
            if self.protected_area_m2 > 0
            else 0.0
        )

    def recall_blocks(self, k: float) -> ZoneRecall:
        """Plants with C_i >= `k` and plants of each block, for the TR@k bootstrap."""
        blocks: dict[BlockKey, list[int]] = {}
        for key, coverage in zip(self.plant_blocks, self.coverages, strict=True):
            row = blocks.setdefault(key, [0, 0])
            row[0] += int(coverage >= k)
            row[1] += 1
        return ZoneRecall({key: (hit, total) for key, (hit, total) in blocks.items()})


def _read_document(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    document: dict[str, Any] = json.loads(raw.decode("utf-8"))
    return document


def _geometries_by_map(document: dict[str, Any]) -> dict[str, list[BaseGeometry]]:
    grouped: dict[str, list[BaseGeometry]] = {}
    for feature in document["features"]:
        geometry = shapely.make_valid(shape(feature["geometry"]))
        grouped.setdefault(str(feature["properties"]["map"]), []).append(geometry)
    return grouped


def load_zone_layer(path: Path) -> ZoneLayer:
    """Read a layer from `predictions/zones/` (one feature per map, in `local_m`)."""
    document = _read_document(path)
    zones: ZonesByMap = {
        map_id: shapely.make_valid(unary_union(parts))
        for map_id, parts in _geometries_by_map(document).items()
    }
    metadata = {k: v for k, v in document.items() if k not in ("type", "features")}
    return ZoneLayer(str(document.get("zone_id", path.name.split(".")[0])), metadata, zones)


def load_footprints(path: Path) -> dict[str, BaseGeometry]:
    """Evaluated area per map saved as polygons (`dataset/grids/*/footprint.geojson`)."""
    return {
        map_id: unary_union(parts)
        for map_id, parts in sorted(_geometries_by_map(_read_document(path)).items())
    }


def load_excluded(path: Path) -> dict[str, list[BaseGeometry]]:
    """Real castor plants outside the ground truth; none if the file is missing."""
    if not path.exists():
        return {}
    return _geometries_by_map(_read_document(path))


def build_zone(
    predictions: Sequence[Prediction],
    conf_threshold: float,
    footprints_m: Mapping[str, BaseGeometry],
    radius_m: float,
    *,
    quad_segs: int = ZONE_QUAD_SEGS,
) -> ZonesByMap:
    """E3 zone of each map: kept predictions, dilated by `radius_m` and clipped to F.

    Args:
        predictions: Stitched predictions, in `local_m`.
        conf_threshold: Minimum confidence (τ, from 0 to 1) to keep a prediction.
        footprints_m: Evaluated area F of each map; defines the maps of the output.
        radius_m: Dilation radius, in meters (0 does not dilate).
        quad_segs: Segments per quarter circle of the dilation disc.

    Returns:
        Zone per map; `None` when no prediction is kept or the zone comes out empty.
    """
    zones: ZonesByMap = {}
    for map_id, footprint in footprints_m.items():
        kept = [
            p.geometry_m
            for p in predictions
            if p.map_id == map_id and p.confidence >= conf_threshold
        ]
        if not kept:
            zones[map_id] = None
            continue
        union = unary_union(kept)
        grown = union.buffer(radius_m, quad_segs=quad_segs) if radius_m > 0 else union
        zone = grown.intersection(footprint)
        zones[map_id] = None if zone.is_empty else zone
    return zones


def score_zone(
    zones: Mapping[str, BaseGeometry | None],
    plants: Sequence[Plant],
    footprints_m: Mapping[str, BaseGeometry],
    *,
    excluded: Mapping[str, Sequence[BaseGeometry]] | None = None,
    protection_radius_m: float = 1.5,
    block_size_m: float = 20.0,
    quad_segs: int = PROTECTION_QUAD_SEGS,
) -> ZoneEvaluation:
    """Score the zone of each map in `footprints_m` against the ground-truth plants.

    Args:
        zones: Zone per map (`None` = nothing sprayed).
        plants: Ground-truth plants, with the original polygons.
        footprints_m: Evaluated area of each map.
        excluded: Real castor plants outside the ground truth: protected like the plants, but left
            out of TR@k and of the plant count.
        protection_radius_m: Radius of the protected surroundings, in meters; whatever the zone
            covers outside it is clean area (W).
        block_size_m: Side of the bootstrap spatial block, in meters.
        quad_segs: Segments per quarter circle of the protected surroundings.
    """
    keys: list[tuple[str, str]] = []
    coverages: list[float] = []
    blocks: list[BlockKey] = []
    zone_m2 = clean_m2 = 0.0
    plant_m2 = missed_m2 = 0.0
    protected_m2 = hit_protected_m2 = 0.0
    n_parts = 0
    for map_id, footprint in footprints_m.items():
        zone = zones.get(map_id)
        map_plants = [p for p in plants if p.map_id == map_id]
        for plant in map_plants:
            keys.append((map_id, plant.plant_id))
            blocks.append(block_key(map_id, plant.geometry_m, block_size_m))
            area_p = float(plant.geometry_m.area)
            covered = float(plant.geometry_m.intersection(zone).area) if zone is not None else 0.0
            coverages.append(covered / max(area_p, 1e-12))
            plant_m2 += area_p
            missed_m2 += max(area_p - covered, 0.0)
        protected_plants = [p.geometry_m for p in map_plants]
        protected_plants += list((excluded or {}).get(map_id, ()))
        protected = (
            unary_union(
                [g.buffer(protection_radius_m, quad_segs=quad_segs) for g in protected_plants]
            ).intersection(footprint)
            if protected_plants
            else None
        )
        if protected is not None and not protected.is_empty:
            protected_m2 += float(protected.area)
        if zone is None:
            continue
        zone_m2 += float(zone.area)
        if protected is not None and not protected.is_empty:
            clean_m2 += float(zone.difference(protected).area)
            hit_protected_m2 += float(zone.intersection(protected).area)
        else:
            clean_m2 += float(zone.area)
        n_parts += len(getattr(zone, "geoms", [zone]))
    footprint_m2 = sum(float(f.area) for f in footprints_m.values())
    return ZoneEvaluation(
        tuple(keys),
        np.asarray(coverages, dtype=np.float64),
        tuple(blocks),
        zone_m2,
        clean_m2,
        footprint_m2,
        n_parts,
        plant_m2,
        missed_m2,
        protected_m2,
        hit_protected_m2,
    )


def missed_in_all(evaluations: Sequence[ZoneEvaluation], k: float) -> int:
    """Plants below `k` coverage in every seed."""
    if not evaluations:
        return 0
    below = np.stack([e.coverages < k for e in evaluations], axis=0)
    return int(below.all(axis=0).sum())
