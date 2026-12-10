"""Stitching, on the map, of the instances of a plant cut by the border between tiles.

With 10 m tiles and ~1.5 m crowns, about 40% of the plants touch a tile border. Two instances
from different tiles become one when (1) both touch the border of their own tile and lie within
`border_gap_m` of each other, or (2) their intersection covers at least
`duplicate_overlap_ratio` of the smaller one. Instances from the same tile are never merged:
the model has already separated them.
"""

from __future__ import annotations

from dataclasses import dataclass

from shapely import STRtree
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

EPS = 1e-9
BORDER_GAP_M = 0.05
DUPLICATE_OVERLAP_RATIO = 0.5


@dataclass(frozen=True)
class TileInstance:
    """Instance from one tile, already in `local_m`."""

    geometry_m: BaseGeometry
    confidence: float
    source_tiles: tuple[str, ...]
    touches_border: bool


class _UnionFind:
    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, idx: int) -> int:
        while self._parent[idx] != idx:
            self._parent[idx] = self._parent[self._parent[idx]]
            idx = self._parent[idx]
        return idx

    def union(self, idx_a: int, idx_b: int) -> None:
        root_a, root_b = self.find(idx_a), self.find(idx_b)
        if root_a != root_b:
            self._parent[root_b] = root_a


def _overlap_over_smaller(geom_a: BaseGeometry, geom_b: BaseGeometry) -> float:
    smaller_m2 = min(float(geom_a.area), float(geom_b.area))
    if smaller_m2 <= EPS:
        return 0.0
    return float(geom_a.intersection(geom_b).area) / smaller_m2


def _same_plant(a: TileInstance, b: TileInstance) -> bool:
    if set(a.source_tiles) & set(b.source_tiles):
        return False
    is_border_pair = a.touches_border and b.touches_border
    if is_border_pair and a.geometry_m.distance(b.geometry_m) <= BORDER_GAP_M:
        return True
    return _overlap_over_smaller(a.geometry_m, b.geometry_m) >= DUPLICATE_OVERLAP_RATIO


def _merge(members: list[TileInstance]) -> TileInstance:
    """Merge a group; the out-and-back buffer closes the gap at the border. Confidence = max."""
    if len(members) == 1:
        return members[0]
    half_gap_m = BORDER_GAP_M / 2.0
    merged = unary_union([m.geometry_m.buffer(half_gap_m) for m in members]).buffer(-half_gap_m)
    return TileInstance(
        geometry_m=make_valid(merged),
        confidence=max(m.confidence for m in members),
        source_tiles=tuple(sorted({t for m in members for t in m.source_tiles})),
        touches_border=any(m.touches_border for m in members),
    )


def stitch(instances: list[TileInstance]) -> list[TileInstance]:
    """One instance per plant, in decreasing order of confidence.

    `instances` are the instances from every tile of one map, in `local_m`. Each merged instance
    keeps the highest confidence of its group and the union of the geometries.
    """
    if not instances:
        return []
    geometries = [inst.geometry_m for inst in instances]
    union_find = _UnionFind(len(instances))
    idx_a, idx_b = STRtree(geometries).query(geometries, predicate="dwithin", distance=BORDER_GAP_M)
    for a, b in zip(idx_a.tolist(), idx_b.tolist(), strict=True):
        if a < b and _same_plant(instances[a], instances[b]):
            union_find.union(a, b)
    groups: dict[int, list[TileInstance]] = {}
    for idx, inst in enumerate(instances):
        groups.setdefault(union_find.find(idx), []).append(inst)
    merged = [_merge(members) for members in groups.values()]
    return sorted(merged, key=lambda inst: inst.confidence, reverse=True)
