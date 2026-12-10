"""Per-plant counts on each map and per-block counts over spatial blocks.

Flow: on each map, predictions with confidence >= threshold are matched to the ground-truth
plants; a plant with no matched prediction is a miss and a prediction with no plant is a false
positive, except one that lies at least half over a real castor plant outside the ground truth
(`excluded_plants.geojson`): that one counts neither as a hit nor as an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from castor_eval.loading import Plant, Prediction
from castor_eval.matching import match_greedy

M2_PER_HA = 10_000.0
IGNORE_MIN_FRACTION = 0.5
"""Minimum fraction of a prediction over an excluded castor plant for it to be ignored."""
BlockKey = tuple[str, int, int]


def over_excluded(
    geometry: BaseGeometry, excluded: BaseGeometry | None, min_fraction: float = IGNORE_MIN_FRACTION
) -> bool:
    """Whether at least `min_fraction` of the prediction's area lies over excluded castor plants."""
    if excluded is None or geometry.area <= 0:
        return False
    return float(geometry.intersection(excluded).area) / float(geometry.area) >= min_fraction


def block_key(map_id: str, geometry: BaseGeometry, block_m: float) -> BlockKey:
    """Bootstrap block: the `block_m` x `block_m` cell of the geometry's representative point."""
    point = geometry.representative_point()
    return (map_id, int(point.x // block_m), int(point.y // block_m))


@dataclass(frozen=True)
class Counts:
    """Hits (TP), false positives (FP) and misses (FN)."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        """TP / (TP + FP); 0 when no prediction is kept."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN); 0 when the ground truth has no plant."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        """2·TP / (2·TP + FP + FN); 0 when the denominator is zero."""
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0


@dataclass(frozen=True)
class RunEvaluation:
    """Result for one seed: counts, evaluated area, per-block counts and recall by size class.

    `detected_by_size_class` maps the plant size class to (detected, total).
    """

    counts: Counts
    evaluated_area_ha: float
    blocks: dict[BlockKey, Counts]
    detected_by_size_class: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def fp_per_ha(self) -> float:
        """False positives per hectare of evaluated area."""
        return self.counts.fp / self.evaluated_area_ha if self.evaluated_area_ha else 0.0

    def block_rows(self) -> Mapping[BlockKey, Sequence[float]]:
        """TP, FP and FN of each block (for the bootstrap)."""
        return {key: (c.tp, c.fp, c.fn) for key, c in self.blocks.items()}

    def statistic(self, summed: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """F1 of the summed counts (TP, FP, FN on the last axis)."""
        tp, fp, fn = summed[..., 0], summed[..., 1], summed[..., 2]
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)


@dataclass
class _Tally:
    """Mutable accumulator used only while evaluating one seed."""

    blocks: dict[BlockKey, list[int]] = field(default_factory=dict)
    by_class: dict[str, list[int]] = field(default_factory=dict)

    def bump(self, map_id: str, geometry: BaseGeometry, column: int, block_m: float) -> None:
        self.blocks.setdefault(block_key(map_id, geometry, block_m), [0, 0, 0])[column] += 1

    def add_plant(self, size_class: str, detected: bool) -> None:
        totals = self.by_class.setdefault(size_class, [0, 0])
        totals[0] += int(detected)
        totals[1] += 1


def _evaluate_map(
    map_id: str,
    predictions: Sequence[Prediction],
    plants: Sequence[Plant],
    params: tuple[float, float, float],
    tally: _Tally,
    excluded: BaseGeometry | None = None,
) -> None:
    conf_threshold, iou_threshold, block_m = params
    kept = [p for p in predictions if p.confidence >= conf_threshold]
    matches = match_greedy(
        [p.geometry_m for p in kept], [p.geometry_m for p in plants], iou_threshold
    )
    hit_plants = set(matches.values())
    for plant_idx, plant in enumerate(plants):
        detected = plant_idx in hit_plants
        tally.bump(map_id, plant.geometry_m, 0 if detected else 2, block_m)
        tally.add_plant(plant.size_class, detected)
    for pred_idx, prediction in enumerate(kept):
        if pred_idx not in matches and not over_excluded(prediction.geometry_m, excluded):
            tally.bump(map_id, prediction.geometry_m, 1, block_m)


def evaluate_run(
    predictions: Sequence[Prediction],
    plants: Sequence[Plant],
    footprints_m: dict[str, BaseGeometry],
    conf_threshold: float,
    *,
    iou_threshold: float = 0.5,
    block_size_m: float = 20.0,
    excluded: Mapping[str, Sequence[BaseGeometry]] | None = None,
) -> RunEvaluation:
    """Evaluate one seed with the strict rule (one to one, IoU >= `iou_threshold`).

    Args:
        predictions: Stitched predictions from every map, in `local_m`. Input order does not
            matter: each map is sorted by decreasing confidence before matching.
        plants: Ground-truth plants.
        footprints_m: Evaluated area of each map (m²); defines the evaluated maps and FP/ha.
        conf_threshold: Minimum confidence (τ, from 0 to 1) to keep a prediction.
        iou_threshold: Minimum IoU (from 0 to 1) to match a prediction to a plant.
        block_size_m: Side of the bootstrap spatial block, in meters.
        excluded: Real castor plants outside the ground truth, per map; an unmatched prediction
            over them does not count as a false positive.

    Returns:
        Total, per-block and per-size-class counts, and the evaluated area in hectares.
    """
    tally = _Tally()
    params = (conf_threshold, iou_threshold, block_size_m)
    for map_id in footprints_m:
        map_predictions = sorted(
            (p for p in predictions if p.map_id == map_id), key=lambda p: -p.confidence
        )
        map_plants = [p for p in plants if p.map_id == map_id]
        map_excluded = list((excluded or {}).get(map_id, ()))
        _evaluate_map(
            map_id,
            map_predictions,
            map_plants,
            params,
            tally,
            unary_union(map_excluded) if map_excluded else None,
        )
    blocks = {key: Counts(*values) for key, values in tally.blocks.items()}
    totals = [sum(c[i] for c in tally.blocks.values()) for i in range(3)]
    area_ha = sum(float(fp.area) for fp in footprints_m.values()) / M2_PER_HA
    by_class = {name: (hit, total) for name, (hit, total) in tally.by_class.items()}
    return RunEvaluation(Counts(*totals), area_ha, blocks, by_class)
